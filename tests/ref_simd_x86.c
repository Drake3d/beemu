// Reference results for tests/test_simd.c, computed by real x86 instructions (x86-64; under Rosetta 2 on
// Apple Silicon). Every MMX/SSE/SSE2 opcode with each prefix, with a register and a memory operand:
// modrm C1 (reg 0, r/m 1) and 01 ([ecx], [rcx] here): the same bytes mean the same in 32- and 64-bit mode.
#include "simd_vec.h"
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#if !defined(__x86_64__)
int main(void) { return 77; }
#else

static uint64_t g_rng = 0x9E3779B97F4A7C15ull;
static uint64_t rnd(void) { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17; return g_rng; }

static bool g_tame;                       // mostly ordinary values (what the generated code handles)

static uint32_t f32(void)
{
    static const uint32_t sp[] = { 0, 0x80000000u, 0x7F800000u, 0xFF800000u, 0x7FC00001u, 0xFFC12345u, 0x7F800001u, 0xFFA00000u,
        1, 0x807FFFFFu, 0x00800000u, 0x80800000u, 0x7F7FFFFFu, 0x3F800000u, 0xBF800000u, 0x4F000000u, 0xCF000000u, 0x4EFFFFFFu, 0x3F000000u, 0x40200000u };
    uint32_t r = (uint32_t)rnd();
    if (g_tame && rnd() % 32) {
        if (rnd() % 8 == 0) return r & 0x80000000u;
        if (rnd() % 8 == 0) return (r & 0x807FFFFFu) | (uint32_t)(1 + rnd() % 253) << 23;
        return (r & 0x807FFFFFu & (rnd() % 3 ? ~0u : 0xFFF00000u)) | (uint32_t)(127 - 3 + rnd() % 8) << 23;
    }
    switch (rnd() % 8) {
    case 0: case 1: return sp[r % (sizeof sp / sizeof *sp)];
    case 2:  return r;
    case 3:  return (r & 0x80FFFFFFu) % 0x81000000u;                          // tiny
    default: return (r & 0x807FFFFFu) | (uint32_t)(127 - 12 + rnd() % 24) << 23;
    }
}
static uint64_t f64(void)
{
    static const uint64_t sp[] = { 0, 1ull << 63, 0x7FF0000000000000ull, 0xFFF0000000000000ull, 0x7FF8000000000001ull, 0xFFF8123456789ABCull,
        0x7FF0000000000001ull, 0xFFF4000000000000ull, 1, 0x800FFFFFFFFFFFFFull, 0x0010000000000000ull, 0x7FEFFFFFFFFFFFFFull, 0x3FF0000000000000ull,
        0xC1E0000000000000ull, 0x41E0000000000000ull, 0x41DFFFFFFFC00000ull, 0xC1E0000000100000ull, 0x3FE0000000000000ull, 0x4004000000000000ull,
        0x47EFFFFFF0000000ull, 0x380FFFFFFFFFFFFFull, 0x36A0000000000000ull };
    uint64_t r = rnd();
    if (g_tame && rnd() % 32) {
        if (rnd() % 8 == 0) return r & 1ull << 63;
        if (rnd() % 8 == 0) return (r & 0x800FFFFFFFFFFFFFull) | (1 + rnd() % 2045) << 52;
        return (r & 0x800FFFFFFFFFFFFFull & (rnd() % 3 ? ~0ull : 0xFFFF000000000000ull)) | (uint64_t)(1023 - 3 + rnd() % 8) << 52;
    }
    switch (rnd() % 8) {
    case 0: case 1: return sp[r % (sizeof sp / sizeof *sp)];
    case 2:  return r;
    case 3:  return (r & 0x800FFFFFFFFFFFFFull) | (uint64_t)(1023 - 150 + rnd() % 300) << 52;     // around single's range
    default: return (r & 0x800FFFFFFFFFFFFFull) | (uint64_t)(1023 - 12 + rnd() % 48) << 52;
    }
}
static uint64_t q(int kind)
{
    static const uint64_t sp[] = { 0, ~0ull, 0x8000800080008000ull, 0x7FFF7FFF7FFF7FFFull, 0x8080808080808080ull, 0x7F7F7F7F7F7F7F7Full,
        0x8000000080000000ull, 0x7FFFFFFF7FFFFFFFull, 0x0001000100010001ull, 0x00FF00FF00FF00FFull, 0x0100010001000100ull };
    switch (kind) {
    case 0:  return rnd();
    case 1:  return sp[rnd() % (sizeof sp / sizeof *sp)] ^ (rnd() & 0x0000000100000001ull);
    case 2:  return rnd() % 72;                                                 // shift counts
    case 3: case 4: { uint64_t lo = f32(); return (uint64_t)f32() << 32 | lo; }
    default: return f64();
    }
}

static bool valid(uint8_t op, int p)      // forms that exist up to SSE2 (p: 0 none, 1 = 66, 2 = F3, 3 = F2)
{
#define IN(a, b) (op >= (a) && op <= (b))
    static const uint8_t f3[] = { 0x10,0x11,0x2A,0x2C,0x2D,0x51,0x52,0x53,0x58,0x59,0x5A,0x5B,0x5C,0x5D,0x5E,0x5F,0x6F,0x70,0x7E,0x7F,0xC2,0xD6,0xE6 };
    static const uint8_t f2[] = { 0x10,0x11,0x2A,0x2C,0x2D,0x51,0x58,0x59,0x5A,0x5C,0x5D,0x5E,0x5F,0x70,0xC2,0xD6,0xE6 };
    bool any = IN(0x10,0x17) || IN(0x28,0x2F) || IN(0x50,0x76) || op == 0x7E || op == 0x7F || op == 0xC2 || IN(0xC4,0xC6) || IN(0xD1,0xFE);
    if (p == 0) return any && op != 0x6C && op != 0x6D && op != 0xD6 && op != 0xE6;
    if (p == 1) return any && op != 0x52 && op != 0x53;
    const uint8_t *t = p == 2 ? f3 : f2;
    for (size_t i = 0; i < (p == 2 ? sizeof f3 : sizeof f2); i++) if (t[i] == op) return true;
    return false;
}

int main(int argc, char **argv)
{
    int per_form = argc > 1 ? atoi(argv[1]) : 1000;
    uint8_t *page = mmap(NULL, 4096, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (page == MAP_FAILED) return 77;
    static const uint8_t pre[4] = { 0, 0x66, 0xF3, 0xF2 };
    for (int o = 0x10; o < 0xFF; o++)
        for (int p = 0; p < 4; p++)
            for (int form = 0; form < 2; form++) {
                uint8_t op = (uint8_t)o;
                if (!valid(op, p)) continue;
                bool shift = op >= 0x71 && op <= 0x73;
                bool reg_only = shift || op == 0x50 || op == 0xC5 || op == 0xD7 || op == 0xF7 || (op == 0xD6 && p > 1);
                bool mem_only = op == 0x13 || op == 0x17 || op == 0x2B || op == 0xE7 || ((op == 0x12 || op == 0x16) && p == 1);
                if (form ? reg_only : mem_only) continue;
                bool imm = (op >= 0x70 && op <= 0x73) || op == 0xC2 || (op >= 0xC4 && op <= 0xC6);
                for (int v = 0; v < per_form; v++) {
                    simd_vec_t t;
                    memset(&t, 0, sizeof t);
                    uint8_t n = 0, modrm = form ? 0x01 : 0xC1;
                    if (shift) {
                        static const uint8_t g[] = { 2, 4, 6, 3, 7 };
                        uint8_t r = g[rnd() % (op != 0x73 ? 3 : p == 1 ? 5 : 3)];
                        if (op == 0x73 && r == 4) r = 2;
                        modrm = (uint8_t)(0xC1 | r << 3);
                    }
                    if (p) t.code[n++] = pre[p];
                    t.code[n++] = 0x0F; t.code[n++] = op; t.code[n++] = modrm;
                    if (imm) t.code[n++] = op == 0xC2 ? (uint8_t)(rnd() & 7) : shift && (rnd() & 7) ? (uint8_t)(rnd() % 66) : (uint8_t)rnd();
                    t.len = n; t.prefix = (uint8_t)p; t.op = op; t.memform = (uint8_t)form;
                    memcpy(page, t.code, n); page[n] = 0xC3;

                    int k1 = (int)(rnd() % 6), k2 = rnd() % 4 ? k1 : (int)(rnd() % 6);
                    bool fp = (op >= 0x51 && op <= 0x5F) || op == 0xC2 || op == 0xE6 || (op >= 0x2A && op <= 0x2F);
                    g_tame = fp && rnd() % 2;
                    if (g_tame) k1 = k2 = (op == 0x5B || op == 0x5A ? p == 1 || (p == 3 && op == 0x5A) : p & 1) ? 5 : 3;
                    for (int i = 0; i < 2; i++) { t.in.xmm[0][i] = q(k1 == 2 ? 0 : k1); t.in.xmm[1][i] = i ? q(0) : q(k2); t.in.mem[i] = q(k2); }
                    if (k2 != 2) t.in.xmm[1][1] = q(k2); else if (rnd() & 1) t.in.xmm[1][1] = 0;
                    if (op == 0x51 && g_tame) {                // square roots of positive numbers
                        uint64_t m = p & 1 ? ~(1ull << 63) : 0x7FFFFFFF7FFFFFFFull;
                        for (int i = 0; i < 2; i++) { t.in.xmm[1][i] &= m; t.in.mem[i] &= m; }
                    }
                    t.in.mm[0] = q(k1 == 2 ? 0 : k1); t.in.mm[1] = q(k2);
                    if (rnd() % 6 == 0) { t.in.xmm[1][0] = t.in.xmm[0][0]; t.in.mem[0] = t.in.xmm[0][0]; }
                    t.in.eax = (uint32_t)rnd(); t.in.ecx = (uint32_t)q(rnd() & 1);
                    t.in.mxcsr = 0x1F80u | (uint32_t)(rnd() % 4) << 13 | (rnd() % 6 == 0 ? 0x8000u : 0) | (rnd() % 6 == 0 ? 0x40u : 0);
                    // Usually as in a program that has been running for a while: defaults and PE already set (what
                    // the generated code handles), sometimes other flags as well.
                    if (rnd() % 4) t.in.mxcsr = rnd() % 3 ? 0x1FA0u : 0x1F80u;
                    if (rnd() % 4 == 0) t.in.mxcsr |= (uint32_t)rnd() & 0x3Fu;

                    _Alignas(16) simd_regs_t r = t.in;
                    uint64_t fl, rcx = form ? (uint64_t)(uintptr_t)r.mem : r.ecx;
                    __asm__ volatile(
                        "movaps (%%rbx), %%xmm0\n\tmovaps 16(%%rbx), %%xmm1\n\t"
                        "movq 32(%%rbx), %%mm0\n\tmovq 40(%%rbx), %%mm1\n\t"
                        "ldmxcsr 72(%%rbx)\n\tmovl 64(%%rbx), %%eax\n\txorl %%edx, %%edx\n\t"
                        "call *%[fn]\n\tpushfq\n\tpopq %[fl]\n\t"
                        "movaps %%xmm0, (%%rbx)\n\tmovaps %%xmm1, 16(%%rbx)\n\t"
                        "movq %%mm0, 32(%%rbx)\n\tmovq %%mm1, 40(%%rbx)\n\t"
                        "stmxcsr 72(%%rbx)\n\tmovl %%eax, 64(%%rbx)\n\temms\n\t"
                        : [fl] "=&r"(fl), "+c"(rcx)
                        : [fn] "r"(page), "b"(&r), "D"(r.mem)
                        : "rax", "rdx", "xmm0", "xmm1", "memory", "cc");
                    r.eflags = (uint32_t)fl & 0x8D5u;
                    r.ecx = form ? 0 : (uint32_t)rcx;
                    t.out = r;
                    uint32_t def = 0x1F80; __asm__ volatile("ldmxcsr %0" : : "m"(def));
                    fwrite(&t, sizeof t, 1, stdout);
                }
            }
    return 0;
}
#endif
