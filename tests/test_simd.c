// MMX, SSE and SSE2 checked against real x86 results (ref_simd_x86, under Rosetta 2 on Apple Silicon): the
// same machine code runs through the JIT; registers, memory, EFLAGS of the COMIS forms and the MXCSR
// exception flags must match. Exits 77 (skipped) when the reference can't run.
#include "cpu.h"
#include "flags.h"
#include "jit.h"
#include "mem.h"
#include "simd.h"
#include "simd_vec.h"
#include "system.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { A_CODE = 0x1000, A_MEM = 0x8000 };

static bool near_f(uint32_t a, uint32_t b)      // RCP/RSQRT: within Intel's 1.5 * 2^-12 of each other
{
    float x, y; memcpy(&x, &a, 4); memcpy(&y, &b, 4);
    return a == b || fabsf(x - y) <= fabsf(x) * 0x1p-10f || (fabsf(x) < 0x1p-125f && fabsf(y) < 0x1p-125f);
}

int main(void)
{
#if !defined(__aarch64__)
    return 77;
#else
    FILE *f = popen(REF_SIMD " 400", "r");
    if (!f) return 77;
    mem_bus_t *bus = mem_create();
    mem_map_ram(bus, 0, 1 << 20, mem_alloc_host(1 << 20));
    jit_t *jit = jit_create(bus, 8 << 20);
    static cpu_t c;
    cpu_init(&c, 0);
    c.model = CPU_PENTIUM_M;
    c.mem = bus;
    simd_vec_t v;
    long n = 0, bad = 0, flag_bad = 0;
    int form_bad[4][256][2] = { 0 };
    static long runs[4][256][2], in_c[4][256][2];    // how often the C version did the work
    uint8_t last[9] = { 0 };
    while (fread(&v, sizeof v, 1, f) == 1) {
        uint8_t code[9];
        memcpy(code, v.code, 8); code[v.len] = 0xF4;    // hlt
        if (memcmp(code, last, sizeof code)) { mem_write_block(bus, A_CODE, code, (size_t)v.len + 1); memcpy(last, code, sizeof code); }
        c.cr0 = CR0_PE | CR0_ET | CR0_NE;
        c.cr4 = 0x600;                                   // OSFXSR, OSXMMEXCPT
        for (int i = 0; i < 6; i++) { c.seg[i].base = 0; c.seg[i].limit = 0xFFFFFFFFu; c.seg[i].flags = SEG_G | SEG_DB | SEG_P | SEG_S | (i == S_CS ? 0xB00 : 0x300); }
        c.eip = A_CODE; c.eflags = 2; c.cc_op = CC_OP_EFLAGS; c.halted = false;
        c.gpr[R_EAX] = v.in.eax; c.gpr[R_ECX] = v.memform ? A_MEM : v.in.ecx; c.gpr[R_EDI] = A_MEM; c.gpr[R_ESP] = 0x7000;
        memcpy(c.xmm[0], v.in.xmm[0], 16); memcpy(c.xmm[1], v.in.xmm[1], 16);
        for (int i = 0; i < 2; i++) memcpy(c.st[i], &v.in.mm[i], 8);
        c.fpu_cw = 0x37F; c.fpu_sw = 0; c.mxcsr = v.in.mxcsr;
        mem_write_block(bus, A_MEM, (const uint8_t *)v.in.mem, 16);
        uint64_t before = simd_c_runs;
        jit_exit_t x = jit_run(jit, &c, 4);
        runs[v.prefix][v.op][v.memform]++;
        in_c[v.prefix][v.op][v.memform] += (long)(simd_c_runs - before);
        simd_regs_t r;
        memset(&r, 0, sizeof r);
        memcpy(r.xmm[0], c.xmm[0], 16); memcpy(r.xmm[1], c.xmm[1], 16);
        for (int i = 0; i < 2; i++) memcpy(&r.mm[i], c.st[i], 8);
        mem_read_block(bus, A_MEM, (uint8_t *)r.mem, 16);
        r.eax = c.gpr[R_EAX]; r.ecx = v.memform ? 0 : c.gpr[R_ECX]; r.mxcsr = c.mxcsr; r.eflags = cpu_calc_flags(&c) & 0x8D5u;
        bool ok = x == JIT_EXIT_HALT && !memcmp(r.mm, v.out.mm, 16) && !memcmp(r.mem, v.out.mem, 16) && r.eax == v.out.eax && r.ecx == v.out.ecx;
        if (v.op == 0x52 || v.op == 0x53) {
            for (int i = 0; i < 4; i++) ok = ok && near_f((uint32_t)(r.xmm[0][i / 2] >> (32 * (i & 1))), (uint32_t)(v.out.xmm[0][i / 2] >> (32 * (i & 1))));
        } else ok = ok && !memcmp(r.xmm, v.out.xmm, 32);
        if (v.op == 0x2E || v.op == 0x2F) ok = ok && r.eflags == v.out.eflags;
        // CMPUNORDxx/CMPORDxx of a NaN with a denormal: Rosetta sets DE as well (it tests the operands one by
        // one), only for these predicates; by Intel's priority rules a NaN operand suppresses DE.
        uint32_t skip = v.op == 0xC2 && (v.code[v.len - 1] & 3) == 3 ? 2u : 0;
        bool fok = !((r.mxcsr ^ v.out.mxcsr) & ~skip);
        n++;
        if (!ok) bad++;
        if (!fok) flag_bad++;
        if ((!ok || !fok) && form_bad[v.prefix][v.op][v.memform]++ < 1) {
            printf("%s op %02X prefix %d %s imm %02X exit %d mxcsr in %04X\n", ok ? "FLAGS" : "FAIL", v.op, v.prefix, v.memform ? "mem" : "reg", v.code[v.len - 1], x, v.in.mxcsr);
#define SHOW(t, s) printf("  %s xmm0 %016llX%016llX xmm1 %016llX%016llX mm %016llX %016llX mem %016llX%016llX eax %08X fl %03X mx %04X\n", t, \
    (unsigned long long)s.xmm[0][1], (unsigned long long)s.xmm[0][0], (unsigned long long)s.xmm[1][1], (unsigned long long)s.xmm[1][0], \
    (unsigned long long)s.mm[0], (unsigned long long)s.mm[1], (unsigned long long)s.mem[1], (unsigned long long)s.mem[0], s.eax, s.eflags, s.mxcsr)
            SHOW("in  ", v.in); SHOW("x86 ", v.out); SHOW("here", r);
        }
    }
    int rc = pclose(f);
    if (n == 0) { printf("reference did not run (%d): skipped\n", rc); return 77; }
    // Every form with generated code must really have used it for a good part of its vectors.
    long forms = 0, idle = 0;
    for (int p = 0; p < 4; p++) for (int o = 0; o < 256; o++) for (int m = 0; m < 2; m++) {
        long t = runs[p][o][m], k = in_c[p][o][m];
        if (!t || k == t) continue;
        forms++;
        if (t - k < t / 8) { idle++; printf("op %02X prefix %d %s: only %ld of %ld in generated code\n", o, p, m ? "mem" : "reg", t - k, t); }
    }
    printf("%ld forms have generated code\n", forms);
    if (forms < 330 || idle) { printf("FAIL: too little of it was tested\n"); bad++; }
    printf("%ld vectors, %ld wrong results, %ld wrong MXCSR flags\n", n, bad, flag_bad);
    return bad || flag_bad ? 1 : 0;
#endif
}
