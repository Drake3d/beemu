// Random guest programs, run twice: by the JIT as it is, in random slices, and by a plain one that
// translates one instruction at a time with every optimization off (the C helpers and the simple
// code, which test_alu checks against real x86). Registers, flags and all memory must agree at the
// end. The programs have forward branches inside a loop, calls, a page that faults and is mapped by
// a #PF handler (so every faulting instruction must restart exactly), #DE, #GP, MMX and SSE, segments with a base,
// REP string operations and stores into their own code. A failing program is reduced and printed.
//   test_fuzz [programs [first seed]]
#include "cpu.h"
#include "decode.h"
#include "flags.h"
#include "io.h"
#include "jit.h"
#include "mem.h"
#include "simd.h"
#include "system.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RAM_SIZE 0x80000u      // identity-mapped; above it nothing is
#define PD   0x1000u
#define PT   0x2000u
#define GDT  0x4000u
#define IDT  0x5000u
#define VARS 0x6000u           // +0 where #DE resumes, +4 loop counter
#define HND  0x8000u
#define CODE 0x10000u
#define DATA 0x20000u
#define TRAP 0x23000u          // the page that starts each round not present or read-only
#define STACK 0x28000u
#define MAXU 90

static uint64_t rng;
static uint32_t rnd(void)
{
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return (uint32_t)(rng >> 16);
}
static uint32_t below(uint32_t n) { return rnd() % n; }
static uint32_t value(void)
{
    static const uint32_t v[] = { 0, 1, 2, 0x7F, 0x80, 0xFF, 0x7FFF, 0x8000, 0xFFFF, 0x7FFFFFFF, 0x80000000u, 0xFFFFFFFFu, 31, 32, 33 };
    return below(3) ? rnd() : v[below(sizeof v / sizeof *v)];
}

typedef struct {
    uint8_t b[48];
    int     n;
    int     jump;          // offset of a rel32 to a later unit, or -1
    int     skip;          // ... how many units ahead
    int     next32;        // offset of a dword that gets the next unit's address, or -1
    int     smc;           // offset of a disp32 that gets the address of some unit's immediate, or -1
    int     imm;           // offset of an imm32 that may be overwritten, or -1
    bool    off;           // reduced away
} unit_t;

static unit_t U[MAXU];
static int nu;
static unit_t *u;

static void b1(uint32_t v) { u->b[u->n++] = (uint8_t)v; }
static void b4(uint32_t v) { memcpy(u->b + u->n, &v, 4); u->n += 4; }

static const int REGS[6] = { 0, 1, 2, 3, 6, 7 };
static int reg(void) { return REGS[below(6)]; }            // not ESP or EBP

static uint32_t addr(void)
{
    switch (below(8)) {
    case 0:  return DATA + 0xFF8u + below(8);               // may cross a page
    case 1:  return TRAP - 4u + below(0x40);
    default: return DATA + (below(3) ? below(16) * 4u : below(0x300));
    }
}

typedef struct { int kind, idx, scale; uint32_t disp; } ea_t;   // 0 [disp32], 1 [ebp+d8], 2 [ebp+idx*s+d32], 3 [esp+d8]

static ea_t ea(void)                                        // may emit code that limits the index
{
    ea_t e = { (int)below(4), REGS[below(4)], (int)below(4), 0 };
    if (e.kind == 0) e.disp = addr();
    else if (e.kind == 2) {
        e.disp = addr() - (DATA + 0x800u);
        if (below(2)) { b1(0x0F); b1(0xB6); b1(0xC0u | (uint32_t)e.idx << 3 | (uint32_t)e.idx); }   // movzx idx, low byte
        else          { b1(0x81); b1(0xE0u | (uint32_t)e.idx); b4(0xFF); }                          // and idx, 255
    } else e.disp = below(60);
    return e;
}

static void modrm_mem(int r, ea_t e)
{
    uint32_t rr = (uint32_t)r << 3;
    switch (e.kind) {
    case 0:  b1(5 | rr); b4(e.disp); break;
    case 1:  b1(0x45 | rr); b1(e.disp); break;
    case 2:  b1(0x84 | rr); b1((uint32_t)e.scale << 6 | (uint32_t)e.idx << 3 | 5); b4(e.disp); break;
    default: b1(0x44 | rr); b1(0x24); b1(e.disp); break;
    }
}

// [66] [0F] op /r with a register or memory operand; size 1, 2 or 4.
static void rm(uint32_t op, int r, int size, bool mem)
{
    ea_t e = { 0 };
    if (mem) e = ea();
    if (size == 2) b1(0x66);
    if (op >> 8) b1(op >> 8);
    b1(op);
    if (mem) modrm_mem(r, e);
    else b1(0xC0u | (uint32_t)r << 3 | (uint32_t)(size == 1 ? (int)below(8) : reg()));
}

static int size(void) { return below(3) ? 4 : below(2) ? 1 : 2; }
static uint32_t w(int s) { return s != 1; }
static void immz(int s) { if (s == 4) { u->imm = u->n; b4(value()); } else if (s == 2) { b1(rnd()); b1(rnd()); } else b1(rnd()); }

// An MMX, SSE or SSE2 instruction with random registers or a memory operand.
static void simd(void)
{
    static const uint8_t pre[4] = { 0, 0x66, 0xF3, 0xF2 };
    if (below(9) == 0) {                                                            // x87 in between
        static const uint8_t f[] = { 0xE8, 0xEE, 0xC9, 0xC0, 0xE0 };                // fld1 fldz fxch fld fchs
        if (below(3) == 0) { b1(0x0F); b1(0x77); }                                  // emms
        if (below(3) == 0) { b1(0xD9); b1(0xC8u | below(8)); }                      // fxch st(i)
        else if (below(4)) { b1(0xD9); b1(f[below(5)]); } else { b1(0xDD); b1(0xD8); }   // fstp st0
        return;
    }
    static cpu_t pm;
    pm.model = CPU_PENTIUM_M;
    uint32_t p, op;
    insn_t t = { .op = OP_SIMD };
    do {
        p = below(4); op = 0x10 + below(0xEF);
        if (below(3) == 0) op = 0x51 + below(15);
        t.opcode = (uint16_t)(0x0F00 | op); t.opsz66 = p == 1; t.rep = p == 2 ? 1 : p == 3 ? 2 : 0;
    } while (!simd_opcode((uint8_t)op) || op == 0xAE || op == 0xF0 || op == 0xF7 || !simd_allowed(&pm, &t));
    bool mmx = p == 0 && ((op >= 0x60 && op <= 0x7F) || op == 0xC4 || op == 0xC5 || op >= 0xD1), shift = op >= 0x71 && op <= 0x73;
    bool reg_only = shift || op == 0x50 || op == 0xC5 || op == 0xD7 || (op == 0xD6 && p > 1) || op == 0x77;
    bool mem_only = op == 0x13 || op == 0x17 || op == 0x2B || op == 0xE7 || op == 0xC3 || ((op == 0x12 || op == 0x16) && p == 1);
    bool imm = (op >= 0x70 && op <= 0x73) || op == 0xC2 || (op >= 0xC4 && op <= 0xC6);
    bool m = mem_only || (!reg_only && below(2));
    bool any = mmx || (p >= 2 && op != 0x5B && op != 0x70 && !(op == 0xE6 && p == 3)) || (op >= 0x10 && op <= 0x13) || op == 0x16 || op == 0x17 || op == 0x7E || op == 0x6E || op == 0xD6 ||
               op == 0xC3 || op == 0xC4 || (op == 0x5A && p == 0) || ((op == 0x2A || op == 0x2C || op == 0x2D) && p == 0) || op == 0x2A ||
               op == 0x2E || op == 0x2F;                                            // no alignment needed
    int r = (int)below(8), e = (int)below(8);
    if (op == 0x50 || op == 0xC5 || op == 0xD7 || ((op == 0x2C || op == 0x2D) && p >= 2)) r = reg();    // to a general register
    if (op == 0x7E && p != 2) e = reg();
    if (shift) { static const uint8_t g[] = { 2, 4, 6, 3, 7 }; r = g[below(op == 0x73 && p == 1 ? 5 : 3)]; if (op == 0x73 && r == 4) r = 2; }
    ea_t a = { 0 };
    if (m && any) a = ea();
    else if (m) {
        a.disp = below(6) ? DATA + (below(0x300) & ~15u) : TRAP + (below(0x40) & ~15u);
        if (below(12) == 0) { b1(0xC7); b1(5); b4(VARS); u->next32 = u->n; b4(0); a.disp += 1 + below(15); }     // #GP
    }
    if (p) b1(pre[p]);
    b1(0x0F); b1(op);
    if (op == 0x77) return;
    if (m) modrm_mem(r, a); else b1(0xC0u | (uint32_t)r << 3 | (uint32_t)e);
    if (imm) b1(shift ? below(70) : rnd());
    if ((op == 0x2E || op == 0x2F) && below(4))
        for (int i = 0; i < 2; i++) { b1(0x0F); b1(0x90u | below(16)); b1(0xC0u | (uint32_t)REGS[below(4)]); }   // setcc
}

static void gen(void)
{
    u = &U[nu++];
    *u = (unit_t){ .jump = -1, .next32 = -1, .smc = -1, .imm = -1 };
    int s = size(), k = (int)below(8), r = s == 1 ? (int)below(8) : reg();
    bool m = below(2);
    switch (below(60)) {
    case 44: case 45: case 46: case 47: case 48: case 49: case 50: case 51:
    case 52: case 53: case 54: case 55: case 56: case 57: case 58: case 59: simd(); break;
    case 0: case 1: case 2: rm((uint32_t)k << 3 | w(s), r, s, m); break;            // alu r/m, r
    case 3: case 4:         rm((uint32_t)k << 3 | 2 | w(s), r, s, m); break;        // alu r, r/m
    case 5: case 6: rm(0x80 | w(s), k, s, m); immz(s); break;
    case 7: rm(0x83, k, s == 1 ? 4 : s, m); b1(rnd()); break;
    case 8: rm(0x88 | w(s), r, s, m); break;
    case 9: rm(0x8A | w(s), r, s, m); break;
    case 10: rm(0xC6 | w(s), 0, s, m); immz(s); break;
    case 11: rm(0xFE | w(s), (int)below(2), s, m); break;                           // inc dec
    case 12: b1((below(2) ? 0x40u : 0x48u) | (uint32_t)reg()); break;
    case 13: rm(0xF6 | w(s), 2 + (int)below(2), s, m); break;                       // not neg
    case 14: rm(0x84 | w(s), r, s, m); break;                                       // test
    case 15: rm(0x86 | w(s), r, s, m); break;                                       // xchg
    case 16: case 17: rm(0xC0 | w(s), k, s, m); b1(rnd()); break;                   // shift by imm
    case 18: rm(0xD2 | w(s), k, s, m); break;                                       // shift by cl
    case 19: rm(0xD0 | w(s), k, s, m); break;                                       // shift by 1
    case 20: rm(below(2) ? 0x0FA4 : 0x0FAC, reg(), s == 1 ? 4 : 4, m); b1(rnd()); break;
    case 21: rm(below(2) ? 0x0FA5 : 0x0FAD, reg(), 4, m); break;
    case 22: rm(0xF6 | w(s), 4 + (int)below(2), s, m); break;                       // mul imul
    case 23: if (below(2)) rm(0x0FAF, reg(), s == 1 ? 4 : s, m); else { rm(0x6B, reg(), s == 1 ? 4 : s, m); b1(rnd()); } break;
    case 24:                                                                        // div idiv, sometimes in range
        b1(0xC7); b1(5); b4(VARS); u->next32 = u->n; b4(0);
        if (below(2)) { b1(0x99); }
        else if (below(2)) { b1(0x31); b1(0xD2); }
        rm(0xF6 | w(s), 6 + (int)below(2), s, m);
        break;
    case 25: case 26: {                                                             // bt bts btr btc
        int s2 = s == 1 ? 4 : s, op = (int)below(4);
        if (below(2)) { rm(0x0FBA, 4 + op, s2, m); b1(rnd()); break; }
        int o = REGS[1 + below(3)];
        if (m) { b1(0x0F); b1(0xBE); b1(0xC0u | (uint32_t)o << 3 | (uint32_t)o); }  // movsx: bit -128..127
        ea_t e = { 1, 0, 0, 0x40 };
        if (s2 == 2) b1(0x66);
        b1(0x0F); b1(0xA3u + 8u * (uint32_t)op);
        if (m) modrm_mem(o, e); else b1(0xC0u | (uint32_t)o << 3 | (uint32_t)reg());
        break;
    }
    case 27: rm(below(2) ? 0x0FBC : 0x0FBD, reg(), 4, m); break;
    case 28: rm(0x0FB0 | w(s), r, s, m); break;                                     // cmpxchg
    case 29: rm(0x0FC0 | w(s), r, s, m); break;                                     // xadd
    case 30: rm(0x0F40 | below(16), reg(), 4, m); break;                            // cmovcc
    case 31: rm(0x0F90 | below(16), 0, 1, m); break;                                // setcc
    case 32: rm(0x0FB6 | (below(2) << 3) | below(2), reg(), 4, m); break;           // movzx movsx
    case 33: { ea_t e = ea(); b1(0x8D); modrm_mem(reg(), e); break; }
    case 34:
        switch (below(6)) {
        case 0: b1(0x50u | below(8)); break;
        case 1: b1(0x58u | (uint32_t)reg()); break;
        case 2: rm(0xFF, 6, 4, true); break;
        case 3: rm(0x8F, 0, 4, true); break;
        case 4: b1(0x68); u->imm = u->n; b4(value()); break;
        default: b1(0x55); b1(0x89); b1(0xE5); b1(0x50); b1(0xC9); break;           // push ebp; mov ebp,esp; push eax; leave
        }
        break;
    case 35:
        if (below(2)) { b1(0x60); break; }
        b1(0x61); b1(0xBD); b4(DATA + 0x800u);                                      // popa; mov ebp, base
        break;
    case 36:
        if (below(2)) { b1(0x9C); break; }
        b1(0x68); b4(below(3) ? (rnd() & 0xCD5u) | 2u : rnd() & ~(EFL_TF | EFL_NT | EFL_VM)); b1(0x9D);     // push flags; popf
        break;
    case 37: { static const uint8_t o[] = { 0x98, 0x99, 0x9E, 0x9F, 0xF5, 0xF8, 0xF9, 0xFC, 0xFD }; if (below(4) == 0) b1(0x66); b1(o[below(9)]); break; }
    case 38: b1(0x0F); b1(0xC8u | (uint32_t)reg()); break;                          // bswap
    case 39:
        if (below(3) == 0) { b1(0xE8); b4(0); b1(0x58u | (uint32_t)reg()); break; } // call next; pop
        if (below(2)) { b1(0x68); u->next32 = u->n; b4(0); b1(0xC3); break; }       // push next; ret
        b1(0xB8u | 3); u->next32 = u->n; b4(0); b1(0xFF); b1(0xE3); break;          // mov ebx, next; jmp ebx
    case 40: {                                                                      // string operations
        static const uint8_t o[] = { 0xA4, 0xAA, 0xAC, 0xA6, 0xAE };
        uint32_t op = o[below(5)], a = addr(), n = below(4) ? below(80) : below(0x500);
        b1(0xBE); b4(a);
        b1(0xBF); b4(below(3) ? addr() : a + below(17) - 8);
        b1(0xB9); b4(n);
        b1(below(8) ? 0xFC : 0xFD);
        if (s == 2) b1(0x66);
        if (below(6)) b1(op == 0xA6 || op == 0xAE ? 0xF2u + below(2) : 0xF3u);
        b1(op | w(s));
        b1(0xFC);
        break;
    }
    case 41: {                                                                      // a segment with a base for a while
        static const uint8_t pop[] = { 0x1F, 0x07 };
        uint32_t es = below(2);
        b1(0x6A); b1(0x18); b1(pop[es]);
        for (int i = 0; i < 2; i++) { if (es) b1(0x26); b1(0x01); b1(5u | (uint32_t)reg() << 3); b4(addr()); }
        b1(0x6A); b1(0x10); b1(pop[es]);
        break;
    }
    case 42: {                                                                      // store into code
        static const uint8_t o[] = { 0x88, 0x89, 0x01, 0x31 };
        uint32_t which = below(13);
        if (which < 4)       { b1(o[which]); b1(5u | (uint32_t)reg() << 3); }
        else if (which == 4) { b1(0xFF); b1(5); }                                   // inc
        else if (which == 5) { b1(0x8F); b1(5); }                                   // pop
        else if (which == 6) { b1(0xC7); b1(5); }                                   // mov imm
        else if (which == 7) { b1(0x0F); b1(0xC1); b1(5u | (uint32_t)reg() << 3); } // xadd
        else if (which == 8) { b1(0x0F); b1(0xB1); b1(5u | (uint32_t)reg() << 3); } // cmpxchg
        else if (which == 9) { b1(0x0F); b1(0xBA); b1(0x3D); }                      // btc imm
        else if (which == 10) { b1(0x87); b1(5u | (uint32_t)reg() << 3); }          // xchg
        else if (which == 11) { b1(0xD1); b1(0x25); }                               // shl
        else                 { b1(0xF7); b1(0x1D); }                                // neg
        u->smc = u->n; b4(0);
        if (which == 6) b4(value());
        if (which == 9) b1(rnd());
        break;
    }
    default:                                                                        // compare/branch
        if (below(2)) rm(0x38 | w(s), r, s, m);
        b1(0x0F); b1(0x80u | below(16));
        u->jump = u->n; u->skip = 1 + (int)below(6); b4(0);
        break;
    }
}

static uint32_t at[MAXU + 1];
static uint8_t img[0x8000];
static int img_len;

static void layout(void)
{
    uint8_t *p = img;
    // Start of a round: stack, base, and the trap page not present (even counter) or read-only.
    static const uint8_t head[] = {
        0xBC, 0x00, 0x80, 0x02, 0x00,                                     // mov esp, STACK
        0xBD, 0x00, 0x08, 0x02, 0x00,                                     // mov ebp, DATA + 0x800
        0x9C, 0x50, 0xA1, 0x04, 0x60, 0x00, 0x00, 0x83, 0xE0, 0x01,       // pushf; push eax; mov eax,[counter]; and eax,1
        0x0D, 0x00, 0x30, 0x02, 0x00, 0xA3, 0x8C, 0x20, 0x00, 0x00,       // or eax,TRAP; mov [pte],eax
        0x0F, 0x01, 0x3D, 0x00, 0x30, 0x02, 0x00, 0x58, 0x9D };           // invlpg [TRAP]; pop eax; popf
    memcpy(p, head, sizeof head); p += sizeof head;
    for (int i = 0; i < nu; i++) { at[i] = CODE + (uint32_t)(p - img); p += U[i].n; }
    at[nu] = CODE + (uint32_t)(p - img);
    uint32_t seed = 12345;
    for (int i = 0; i < nu; i++) {
        unit_t *x = &U[i];
        uint8_t *q = img + (at[i] - CODE);
        memcpy(q, x->b, (size_t)x->n);
        if (x->jump >= 0) {
            int t = i + x->skip < nu ? i + x->skip : nu;
            uint32_t rel = at[t] - (at[i] + (uint32_t)x->jump + 4);
            memcpy(q + x->jump, &rel, 4);
        }
        if (x->next32 >= 0) memcpy(q + x->next32, &at[i + 1], 4);
        if (x->smc >= 0) {
            uint32_t a = DATA;
            for (int tries = 0; tries < 40; tries++) {
                seed = seed * 1103515245u + 12345u;
                int t = (int)((seed >> 16) % (uint32_t)nu);
                if (U[t].imm >= 0) { a = at[t] + (uint32_t)U[t].imm; break; }
            }
            memcpy(q + x->smc, &a, 4);
        }
        if (x->off) memset(q, 0x90, (size_t)x->n);
    }
    static const uint8_t dec[] = { 0xFF, 0x0D, 0x04, 0x60, 0x00, 0x00, 0x0F, 0x85 };   // dec [counter]; jnz CODE
    memcpy(p, dec, sizeof dec); p += sizeof dec;
    uint32_t rel = CODE - (CODE + (uint32_t)(p - img) + 4);
    memcpy(p, &rel, 4); p += 4;
    *p++ = 0xF4;
    img_len = (int)(p - img);
}

typedef struct { mem_bus_t *bus; uint8_t *ram; jit_t *jit; cpu_t cpu; } mach_t;
static mach_t A, B;
static uint8_t init_ram[RAM_SIZE];
static uint32_t init_gpr[8], init_xmm[8][4], init_mm[8][2], init_mxcsr;

static void wr4(uint32_t a, uint32_t v) { memcpy(init_ram + a, &v, 4); }
static void gate(int v, uint32_t h) { wr4(IDT + 8u * (uint32_t)v, 8u << 16 | (h & 0xFFFFu)); wr4(IDT + 8u * (uint32_t)v + 4, (h & 0xFFFF0000u) | 0x8E00u); }

static uint32_t number(bool dbl, int i)                             // one dword of a float or double
{
    if (below(12) == 0) return value();
    if (!dbl) return below(8) ? (rnd() & 0x807FFFFFu) | (124 + below(8)) << 23 : 0;
    return i & 1 ? (rnd() & 0x800FFFFFu) | (1020 + below(8)) << 20 : below(2) ? rnd() : 0;
}

static void new_state(void)
{
    memset(init_ram, 0, sizeof init_ram);
    wr4(PD, PT | 3);
    for (uint32_t p = 0; p < RAM_SIZE >> 12; p++) wr4(PT + 4 * p, p << 12 | 3);
    wr4(GDT + 0x08, 0x0000FFFF); wr4(GDT + 0x0C, 0x00CF9B00);
    wr4(GDT + 0x10, 0x0000FFFF); wr4(GDT + 0x14, 0x00CF9300);
    wr4(GDT + 0x18, 0x0010FFFF); wr4(GDT + 0x1C, 0x00CF9300);      // base 0x10
    static const uint8_t de[] = { 0x50, 0x36, 0xA1, 0x00, 0x60, 0x00, 0x00, 0x89, 0x44, 0x24, 0x04, 0x58, 0xCF };
    static const uint8_t pf[] = { 0x36, 0x83, 0x0D, 0x8C, 0x20, 0x00, 0x00, 0x03,           // or dword [ss:pte], 3 (DS may have a base)
                                  0x0F, 0x01, 0x3D, 0x00, 0x30, 0x02, 0x00,                 // invlpg [TRAP]
                                  0x83, 0xC4, 0x04, 0xCF };                                 // add esp, 4; iret
    memcpy(init_ram + HND, de, sizeof de);
    memcpy(init_ram + HND + 0x40, pf, sizeof pf);
    gate(EXC_DE, HND);
    gate(EXC_PF, HND + 0x40);
    static const uint8_t gp[] = { 0x83, 0xC4, 0x04 };              // drop the error code, then as #DE
    memcpy(init_ram + HND + 0xC0, gp, sizeof gp);
    memcpy(init_ram + HND + 0xC0 + sizeof gp, de, sizeof de);
    gate(EXC_GP, HND + 0xC0);
    wr4(VARS + 4, 6);
    for (uint32_t a = DATA; a < STACK + 0x1000; a += 4) wr4(a, value());
    for (int r = 0; r < 8; r++) init_gpr[r] = value();
    // Vector registers and some of the memory hold ordinary numbers, singles or doubles.
    for (int r = 0; r < 8; r++) for (int i = 0; i < 4; i++) init_xmm[r][i] = number(r & 1, i);
    for (int r = 0; r < 8; r++) for (int i = 0; i < 2; i++) init_mm[r][i] = value();
    for (uint32_t a = DATA; a < DATA + 0x200; a += 4) wr4(a, number(a >> 5 & 1, (int)(a >> 2)));
    init_mxcsr = below(4) ? 0x1FA0u : below(2) ? 0x1F80u : 0x1F80u | below(4) << 13 | below(2) << 15 | below(2) << 6;
}

static bool irq_pending;
static int ack(void *o);
static io_bus_t *ports;

static jit_exit_t run(mach_t *m, bool slices)
{
    jit_flush(m->jit);
    memcpy(m->ram, init_ram, RAM_SIZE);
    memcpy(m->ram + CODE, img, (size_t)img_len);
    cpu_t *c = &m->cpu;
    cpu_init(c, 0);
    c->mem = m->bus;
    c->io = ports;
    c->intr_ack = ack; c->intr_opaque = c;
    c->intr_line = irq_pending;
    for (int s = 0; s < 6; s++) {
        c->seg[s].selector = s == S_CS ? 8 : 0x10;
        c->seg[s].base = 0; c->seg[s].limit = 0xFFFFFFFFu;
        c->seg[s].flags = s == S_CS ? 0x00C09B00u : 0x00C09300u;
    }
    c->gdtr.base = GDT; c->gdtr.limit = 0x1F;
    c->idtr.base = IDT; c->idtr.limit = 0x7FF;
    c->cr3 = PD;
    c->cr0 |= CR0_PE | CR0_PG | CR0_WP;
    c->model = CPU_PENTIUM_M;
    c->cr4 = 0x600;                                                 // OSFXSR, OSXMMEXCPT
    c->fpu_cw = 0x37F;
    c->mxcsr = init_mxcsr;
    memcpy(c->xmm, init_xmm, sizeof init_xmm);
    for (int r = 0; r < 8; r++) memcpy(c->st[r], init_mm[r], 8);
    c->eflags = 2;
    memcpy(c->gpr, init_gpr, sizeof init_gpr);
    c->eip = CODE;
    jit_exit_t x = JIT_EXIT_LIMIT;
    uint32_t n = 7;
    for (long blocks = 0; x == JIT_EXIT_LIMIT && blocks < 100000; ) {
        n = n * 1103515245u + 12345u;
        uint64_t b = slices ? 1 + (n >> 16) % 50 : 1000;
        x = jit_run(m->jit, c, b);
        blocks += (long)b;
    }
    return x;
}

static bool same(bool say)
{
    layout();
    jit_exit_t xa = run(&A, true), xb = run(&B, false);
    uint32_t fa = cpu_calc_flags(&A.cpu), fb = cpu_calc_flags(&B.cpu);
    bool ok = xa == xb && A.cpu.eip == B.cpu.eip && fa == fb && A.cpu.cr2 == B.cpu.cr2 &&
              !memcmp(A.cpu.gpr, B.cpu.gpr, sizeof A.cpu.gpr) && !memcmp(A.ram, B.ram, RAM_SIZE) &&
              !memcmp(A.cpu.xmm, B.cpu.xmm, sizeof A.cpu.xmm) && !memcmp(A.cpu.st, B.cpu.st, sizeof A.cpu.st) && A.cpu.mxcsr == B.cpu.mxcsr &&
              A.cpu.fpu_sw == B.cpu.fpu_sw && A.cpu.fpu_tw == B.cpu.fpu_tw;
    if (ok || !say) return ok;
    printf("  exit %d / %d, eip %08x / %08x, flags %06x / %06x (optimized / plain)\n", xa, xb, A.cpu.eip, B.cpu.eip, fa, fb);
    for (int r = 0; r < 8; r++)
        if (A.cpu.gpr[r] != B.cpu.gpr[r]) printf("  r%d %08x / %08x\n", r, A.cpu.gpr[r], B.cpu.gpr[r]);
    for (int r = 0; r < 8; r++) {
        uint64_t x[2], y[2];
        memcpy(x, A.cpu.xmm[r], 16); memcpy(y, B.cpu.xmm[r], 16);
        if (x[0] != y[0] || x[1] != y[1]) printf("  xmm%d %016llx%016llx / %016llx%016llx\n", r, (unsigned long long)x[1], (unsigned long long)x[0], (unsigned long long)y[1], (unsigned long long)y[0]);
        if (memcmp(A.cpu.st[r], B.cpu.st[r], 10)) { memcpy(x, A.cpu.st[r], 8); memcpy(y, B.cpu.st[r], 8); printf("  mm%d %016llx / %016llx (or the exponent)\n", r, (unsigned long long)x[0], (unsigned long long)y[0]); }
    }
    if (A.cpu.mxcsr != B.cpu.mxcsr || A.cpu.fpu_sw != B.cpu.fpu_sw || A.cpu.fpu_tw != B.cpu.fpu_tw)
        printf("  mxcsr %04x / %04x, x87 status %04x / %04x, tags %04x / %04x\n", A.cpu.mxcsr, B.cpu.mxcsr, A.cpu.fpu_sw, B.cpu.fpu_sw, A.cpu.fpu_tw, B.cpu.fpu_tw);
    int shown = 0;
    for (uint32_t a = 0; a < RAM_SIZE && shown < 6; a++)
        if (A.ram[a] != B.ram[a]) { printf("  [%05x] %02x / %02x\n", a, A.ram[a], B.ram[a]); shown++; }
    return false;
}

static void report(uint64_t seed)
{
    printf("FAIL: program %llu\n", (unsigned long long)seed);
    for (bool again = true; again; ) {
        again = false;
        for (int i = 0; i < nu; i++) {
            if (U[i].off) continue;
            U[i].off = true;
            if (same(false)) U[i].off = false; else again = true;
        }
    }
    same(true);
    for (int i = 0; i < nu; i++) {
        if (U[i].off) continue;
        for (int o = 0; o < U[i].n; ) {
            insn_t in;
            uint32_t a = at[i] + (uint32_t)o;
            char text[128];
            if (decode_insn(img + (a - CODE), 15, true, &in) <= 0) { printf("  %05x ?\n", a); break; }
            insn_format(&in, a, text, sizeof text);
            printf("  %05x %s\n", a, text);
            o += in.len;
        }
    }
}

/* ---- interrupts: taken where they should be, also out of chained code ---- */

static int acks, reads;
static int ack(void *o) { cpu_set_intr(o, false); acks++; return 0x20; }
static uint32_t in_raises(void *o, uint16_t port, int size) { (void)port; (void)size; if (++reads == 5) cpu_set_intr(o, true); return 0; }

// Run `p` with the handler (HLT) at vector 0x20; true if it was interrupted at p + at with EBX = ebx.
static bool interrupted(const char *what, const uint8_t *p, int len, uint32_t at_off, uint32_t ebx, bool pending)
{
    new_state();
    memset(init_gpr, 0, sizeof init_gpr);
    init_gpr[R_ESP] = STACK;
    init_ram[HND + 0x80] = 0xF4;
    gate(0x20, HND + 0x80);
    memcpy(img, p, (size_t)len);
    img_len = len;
    acks = reads = 0;
    irq_pending = pending;
    jit_exit_t x = run(&A, false);
    irq_pending = false;
    uint32_t eip;
    memcpy(&eip, A.ram + STACK - 12, 4);
    bool ok = x == JIT_EXIT_HALT && acks == 1 && eip == CODE + at_off && A.cpu.gpr[R_EBX] == ebx;
    if (!ok) printf("FAIL: interrupt %s: exit %d, %d taken, at %05x with ebx %u\n", what, x, acks, eip, A.cpu.gpr[R_EBX]);
    return ok;
}

static bool interrupts(void)
{
    // An interrupt that waits for IF is taken right after POPF or one instruction after STI, in a loop
    // that has run (and been chained) a few times before.
    static const uint8_t popf[] = { 0x43, 0x83, 0xFB, 0x05, 0x75, 0xFA,       // L: inc ebx; cmp ebx,5; jne L
                                    0x68, 0x02, 0x02, 0x00, 0x00, 0x9D,       // push 0x202; popf
                                    0x43, 0xEB, 0xFD };                       // M: inc ebx; jmp M
    // Port 0x99 raises the interrupt on the fifth read, when every jump has been linked. In `sti` the
    // CPU comes back to the dispatcher with IF clear once and is in linked code again at the STI.
    static const uint8_t sti[]  = { 0xFA, 0xE4, 0x99, 0xEB, 0x00,             // L: cli; in al,0x99; jmp +0
                                    0x42, 0xEB, 0x00,                         // inc edx; jmp +0
                                    0xFB, 0x43, 0x41, 0xEB, 0xF3 };           // sti; inc ebx; inc ecx; jmp L
    // One that arrives while linked code runs is taken before the next block.
    static const uint8_t in[]   = { 0xFB, 0xE4, 0x99, 0x43, 0xEB, 0xFB };     // sti; M: in al,0x99; inc ebx; jmp M
    io_register(ports, 0x99, 1, in_raises, NULL, &A.cpu);
    bool ok = interrupted("after POPF", popf, sizeof popf, 12, 5, true);
    ok &= interrupted("after STI", sti, sizeof sti, 10, 5, false);
    ok &= interrupted("from a device", in, sizeof in, 1, 5, false);
    return ok;
}

static mach_t make(void)
{
    mach_t m = { .bus = mem_create(), .ram = mem_alloc_host(RAM_SIZE) };
    mem_map_ram(m.bus, 0, RAM_SIZE, m.ram);
    m.jit = jit_create(m.bus, 4 << 20);
    return m;
}

int main(int argc, char **argv)
{
#if !defined(__aarch64__)
    (void)argc; (void)argv; (void)report; (void)make; (void)new_state; (void)gen;
    printf("(skipped: host is not ARM64)\n");
    return 77;
#else
    static const char *const OFF[] = { "BEEMU_NO_INLINE_MORE", "BEEMU_NO_FLAG_OPT", "BEEMU_NO_SUPERBLOCKS", "BEEMU_NO_FASTMEM",
                                       "BEEMU_NO_JUMP_CACHE", "BEEMU_NO_INLINE_FLAGS", "BEEMU_NO_INLINE_ALU", "BEEMU_NO_CHAIN",
                                       "BEEMU_NO_INLINE_SIMD" };
    long n = argc > 1 ? atol(argv[1]) : 4000, bad = 0, halted = 0;
    uint64_t seed = argc > 2 ? strtoull(argv[2], NULL, 0) : 1;
    ports = io_create();
    A = make();
    for (size_t i = 0; i < sizeof OFF / sizeof *OFF; i++) setenv(OFF[i], "1", 1);
    B = make();
    jit_set_single_step(B.jit, true);
    for (long i = 0; i < n && bad < 5; i++, seed++) {
        rng = seed * 0x9E3779B97F4A7C15ull | 1;
        for (int k = 0; k < 8; k++) rnd();
        nu = 0;
        new_state();
        for (int k = 5 + (int)below(MAXU - 6); k > 0; k--) gen();
        if (!same(false)) { bad++; report(seed); }
        else if (A.cpu.halted) halted++;
    }
    if (!interrupts()) bad++;
    printf("%ld programs, %ld ran to the end, %ld failed\n", n, halted, bad);
    if (halted < n / 2) { printf("FAIL: too few programs ran to the end\n"); bad++; }
    return bad ? 1 : 0;
#endif
}
