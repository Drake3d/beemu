// One vector of the MMX/SSE cross-check: written by tests/ref_simd_x86.c (real x86 results), read by
// tests/test_simd.c, which runs the same machine code through the JIT.
#ifndef SIMD_VEC_H
#define SIMD_VEC_H
#include <stdint.h>

typedef struct {
    uint64_t xmm[2][2];
    uint64_t mm[2];
    uint64_t mem[2];
    uint32_t eax, ecx;      // ecx: random with a register operand; with a memory operand it points to mem
    uint32_t mxcsr, eflags;
} simd_regs_t;

typedef struct {
    uint8_t  code[8], len, prefix, op, memform;
    uint32_t pad;
    simd_regs_t in, out;
} simd_vec_t;

#endif
