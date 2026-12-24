#include "simd.h"
#include "flags.h"
#include "fpu.h"
#include "system.h"

#include <arm_neon.h>
#include <math.h>
#include <string.h>

typedef union {
    uint8x16_t  u8;   int8x16_t  s8;
    uint16x8_t  u16;  int16x8_t  s16;
    uint32x4_t  u32;  int32x4_t  s32;
    uint64x2_t  u64;
    float32x4_t f32;  float64x2_t f64;
    uint8_t b[16]; uint16_t w[8]; uint32_t d[4]; uint64_t q[2];
    float f[4]; double g[2];
} v128;

// Mandatory prefix of the instruction (F3/F2 win over 66).
enum { P_NONE = 0, P_66, P_F3, P_F2 };

// MXCSR exception bits
enum { X_IE = 1, X_DE = 2, X_ZE = 4, X_OE = 8, X_UE = 16, X_PE = 32 };
#define MX_DAZ 0x0040u
#define MX_FTZ 0x8000u
#define CR4_OSFXSR     (1u << 9)
#define CR4_OSXMMEXCPT (1u << 10)

/* ------------------------------------------------------------------ */
/* Which CPU has what                                                  */
/* ------------------------------------------------------------------ */

enum { K_BAD = 0, K_MMX, K_SSE, K_SSE2 };

bool simd_opcode(uint8_t op)
{
    return (op >= 0x10 && op <= 0x17) || (op >= 0x28 && op <= 0x2F) || (op >= 0x50 && op <= 0x77) ||
           op == 0x7E || op == 0x7F || op == 0xAE || (op >= 0xC2 && op <= 0xC6) || (op >= 0xD1 && op <= 0xFE);
}

static int kind_of(uint8_t op, int p)
{
    switch (p) {
    case P_NONE:
        if ((op >= 0x10 && op <= 0x17) || (op >= 0x28 && op <= 0x2F) || (op >= 0x50 && op <= 0x59) ||
            (op >= 0x5C && op <= 0x5F) || op == 0xC2 || op == 0xC6 || op == 0xAE) return K_SSE;
        if (op == 0x5A || op == 0x5B || op == 0xC3 || op == 0xD4 || op == 0xF4 || op == 0xFB) return K_SSE2;
        if (op == 0x6C || op == 0x6D || op == 0xD6 || op == 0xE6) return K_BAD;
        switch (op) {                                   // the Pentium III's additions to MMX
        case 0x70: case 0xC4: case 0xC5: case 0xD7: case 0xDA: case 0xDE: case 0xE0: case 0xE3:
        case 0xE4: case 0xE7: case 0xEA: case 0xEE: case 0xF6: case 0xF7: return K_SSE;
        default: return K_MMX;
        }
    case P_66:
        return op == 0x52 || op == 0x53 || op == 0x77 || op == 0xAE || op == 0xC3 ? K_BAD : K_SSE2;
    case P_F3:
        switch (op) {
        case 0x10: case 0x11: case 0x2A: case 0x2C: case 0x2D: case 0x51: case 0x52: case 0x53: case 0x58:
        case 0x59: case 0x5C: case 0x5D: case 0x5E: case 0x5F: case 0xC2: return K_SSE;
        case 0x5A: case 0x5B: case 0x6F: case 0x70: case 0x7E: case 0x7F: case 0xD6: case 0xE6: return K_SSE2;
        default: return K_BAD;
        }
    default:
        switch (op) {
        case 0x10: case 0x11: case 0x2A: case 0x2C: case 0x2D: case 0x51: case 0x58: case 0x59: case 0x5A:
        case 0x5C: case 0x5D: case 0x5E: case 0x5F: case 0x70: case 0xC2: case 0xD6: case 0xE6: return K_SSE2;
        default: return K_BAD;
        }
    }
}

/* ------------------------------------------------------------------ */
/* Registers and memory                                                */
/* ------------------------------------------------------------------ */

static v128 zero128(void) { v128 v; v.u64 = vdupq_n_u64(0); return v; }
static v128 xget(const cpu_t *c, int r) { v128 v; memcpy(&v, c->xmm[r], 16); return v; }
static void xset(cpu_t *c, int r, v128 v) { memcpy(c->xmm[r], &v, 16); }
static v128 mget(const cpu_t *c, int r) { v128 v = zero128(); memcpy(&v, c->st[r], 8); return v; }

// Any MMX instruction but EMMS: TOP = 0 and all registers valid.
static void mmx_state(cpu_t *c) { c->fpu_sw &= (uint16_t)~0x3800u; c->fpu_tw = 0; }
static void mset(cpu_t *c, int r, v128 v)
{
    memcpy(c->st[r], &v, 8);
    c->st[r][8] = c->st[r][9] = 0xFF;                   // writing MMn sets the exponent field to ones
}

static void rd(cpu_t *c, uint32_t lin, void *out, int n)
{
    const uint8_t *h = cpu_fast_host(c, lin, n, 0);
    if (h) {
        if (n == 16) memcpy(out, h, 16); else if (n == 8) memcpy(out, h, 8); else memcpy(out, h, (size_t)n);
        return;
    }
    for (int i = 0; i < n; i += 4) {
        int k = n - i < 4 ? n - i : 4;
        uint32_t v = cpu_read_lin(c, lin + (uint32_t)i, k);
        memcpy((uint8_t *)out + i, &v, (size_t)k);
    }
}

static void wr(cpu_t *c, uint32_t lin, const void *in, int n)
{
    uint8_t *h = cpu_fast_host(c, lin, n, 1);
    if (h) {
        if (n == 16) memcpy(h, in, 16); else if (n == 8) memcpy(h, in, 8); else memcpy(h, in, (size_t)n);
        return;
    }
    if (n > 4) cpu_probe_write(c, lin, (uint32_t)n);    // nothing written if any part faults
    for (int i = 0; i < n; i += 4) {
        uint32_t v = 0;
        int k = n - i < 4 ? n - i : 4;
        memcpy(&v, (const uint8_t *)in + i, (size_t)k);
        cpu_write_lin(c, lin + (uint32_t)i, v, k);
    }
}

static void aligned(cpu_t *c, uint32_t lin) { if (lin & 15u) cpu_fault(c, EXC_GP, 0); }

/* ------------------------------------------------------------------ */
/* Packed integers (MMX: the low 8 bytes count)                        */
/* ------------------------------------------------------------------ */

// Operands with the MMX halves put together, for the narrowing packs.
static v128 join_lo(v128 a, v128 s) { v128 r; r.u64 = vzip1q_u64(a.u64, s.u64); return r; }

static v128 shift_op(int width, int kind /* 2 srl, 4 sra, 6 sll */, v128 a, uint64_t n)
{
    v128 r = zero128();
    if (kind == 4) { if (n > (uint64_t)width - 1) n = (uint64_t)width - 1; }
    else if (n >= (uint64_t)width) return r;
    int k = kind == 6 ? (int)n : -(int)n;
    switch (width) {
    case 16: if (kind == 4) r.s16 = vshlq_s16(a.s16, vdupq_n_s16((int16_t)k));
             else           r.u16 = vshlq_u16(a.u16, vdupq_n_s16((int16_t)k));
             break;
    case 32: if (kind == 4) r.s32 = vshlq_s32(a.s32, vdupq_n_s32(k));
             else           r.u32 = vshlq_u32(a.u32, vdupq_n_s32(k));
             break;
    default: r.u64 = vshlq_u64(a.u64, vdupq_n_s64(k)); break;
    }
    return r;
}

static v128 pint(uint8_t op, v128 a, v128 s, bool mmx)
{
    v128 r = zero128();
    switch (op) {
    case 0x60: r.u8  = vzip1q_u8 (a.u8,  s.u8);  break;
    case 0x61: r.u16 = vzip1q_u16(a.u16, s.u16); break;
    case 0x62: r.u32 = vzip1q_u32(a.u32, s.u32); break;
    // High halves: for MMX they are the upper half of the full interleave of the low 8 bytes.
    case 0x68: if (mmx) { r.u8  = vzip1q_u8 (a.u8,  s.u8);  r.q[0] = r.q[1]; } else r.u8  = vzip2q_u8 (a.u8,  s.u8);  break;
    case 0x69: if (mmx) { r.u16 = vzip1q_u16(a.u16, s.u16); r.q[0] = r.q[1]; } else r.u16 = vzip2q_u16(a.u16, s.u16); break;
    case 0x6A: if (mmx) { r.u32 = vzip1q_u32(a.u32, s.u32); r.q[0] = r.q[1]; } else r.u32 = vzip2q_u32(a.u32, s.u32); break;
    case 0x6C: r.u64 = vzip1q_u64(a.u64, s.u64); break;
    case 0x6D: r.u64 = vzip2q_u64(a.u64, s.u64); break;
    case 0x63: case 0x67: case 0x6B: {
        if (mmx) { a = join_lo(a, s); s = zero128(); }
        if (op == 0x63)      r.s8  = vcombine_s8 (vqmovn_s16(a.s16),  vqmovn_s16(s.s16));
        else if (op == 0x67) r.u8  = vcombine_u8 (vqmovun_s16(a.s16), vqmovun_s16(s.s16));
        else                 r.s16 = vcombine_s16(vqmovn_s32(a.s32),  vqmovn_s32(s.s32));
        break;
    }
    case 0x64: r.u8  = vcgtq_s8 (a.s8,  s.s8);  break;
    case 0x65: r.u16 = vcgtq_s16(a.s16, s.s16); break;
    case 0x66: r.u32 = vcgtq_s32(a.s32, s.s32); break;
    case 0x74: r.u8  = vceqq_u8 (a.u8,  s.u8);  break;
    case 0x75: r.u16 = vceqq_u16(a.u16, s.u16); break;
    case 0x76: r.u32 = vceqq_u32(a.u32, s.u32); break;
    case 0xD1: return shift_op(16, 2, a, s.q[0]);
    case 0xD2: return shift_op(32, 2, a, s.q[0]);
    case 0xD3: return shift_op(64, 2, a, s.q[0]);
    case 0xE1: return shift_op(16, 4, a, s.q[0]);
    case 0xE2: return shift_op(32, 4, a, s.q[0]);
    case 0xF1: return shift_op(16, 6, a, s.q[0]);
    case 0xF2: return shift_op(32, 6, a, s.q[0]);
    case 0xF3: return shift_op(64, 6, a, s.q[0]);
    case 0xD4: r.u64 = vaddq_u64(a.u64, s.u64); break;
    case 0xD5: r.u16 = vmulq_u16(a.u16, s.u16); break;
    case 0xD8: r.u8  = vqsubq_u8 (a.u8,  s.u8);  break;
    case 0xD9: r.u16 = vqsubq_u16(a.u16, s.u16); break;
    case 0xDA: r.u8  = vminq_u8 (a.u8,  s.u8);  break;
    case 0xDB: r.u8  = vandq_u8 (a.u8,  s.u8);  break;
    case 0xDC: r.u8  = vqaddq_u8 (a.u8,  s.u8);  break;
    case 0xDD: r.u16 = vqaddq_u16(a.u16, s.u16); break;
    case 0xDE: r.u8  = vmaxq_u8 (a.u8,  s.u8);  break;
    case 0xDF: r.u8  = vbicq_u8 (s.u8,  a.u8);  break;
    case 0xE0: r.u8  = vrhaddq_u8 (a.u8,  s.u8);  break;
    case 0xE3: r.u16 = vrhaddq_u16(a.u16, s.u16); break;
    case 0xE4: {
        uint32x4_t lo = vmull_u16(vget_low_u16(a.u16), vget_low_u16(s.u16)), hi = vmull_high_u16(a.u16, s.u16);
        r.u16 = vuzp2q_u16(vreinterpretq_u16_u32(lo), vreinterpretq_u16_u32(hi));
        break;
    }
    case 0xE5: {
        int32x4_t lo = vmull_s16(vget_low_s16(a.s16), vget_low_s16(s.s16)), hi = vmull_high_s16(a.s16, s.s16);
        r.s16 = vuzp2q_s16(vreinterpretq_s16_s32(lo), vreinterpretq_s16_s32(hi));
        break;
    }
    case 0xE8: r.s8  = vqsubq_s8 (a.s8,  s.s8);  break;
    case 0xE9: r.s16 = vqsubq_s16(a.s16, s.s16); break;
    case 0xEA: r.s16 = vminq_s16(a.s16, s.s16); break;
    case 0xEB: r.u8  = vorrq_u8 (a.u8,  s.u8);  break;
    case 0xEC: r.s8  = vqaddq_s8 (a.s8,  s.s8);  break;
    case 0xED: r.s16 = vqaddq_s16(a.s16, s.s16); break;
    case 0xEE: r.s16 = vmaxq_s16(a.s16, s.s16); break;
    case 0xEF: r.u8  = veorq_u8 (a.u8,  s.u8);  break;
    case 0xF4: r.u64 = vmull_u32(vmovn_u64(a.u64), vmovn_u64(s.u64)); break;
    case 0xF5: {
        int32x4_t lo = vmull_s16(vget_low_s16(a.s16), vget_low_s16(s.s16)), hi = vmull_high_s16(a.s16, s.s16);
        r.s32 = vpaddq_s32(lo, hi);
        break;
    }
    case 0xF6: r.u64 = vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(vabdq_u8(a.u8, s.u8)))); break;
    case 0xF8: r.u8  = vsubq_u8 (a.u8,  s.u8);  break;
    case 0xF9: r.u16 = vsubq_u16(a.u16, s.u16); break;
    case 0xFA: r.u32 = vsubq_u32(a.u32, s.u32); break;
    case 0xFB: r.u64 = vsubq_u64(a.u64, s.u64); break;
    case 0xFC: r.u8  = vaddq_u8 (a.u8,  s.u8);  break;
    case 0xFD: r.u16 = vaddq_u16(a.u16, s.u16); break;
    case 0xFE: r.u32 = vaddq_u32(a.u32, s.u32); break;
    default: break;
    }
    return r;
}

static bool is_pint(uint8_t op)
{
    return (op >= 0x60 && op <= 0x6D) || (op >= 0x74 && op <= 0x76) || (op >= 0xD1 && op <= 0xD5) ||
           (op >= 0xD8 && op <= 0xE5) || (op >= 0xE8 && op <= 0xEF) || (op >= 0xF1 && op <= 0xF6) || op >= 0xF8;
}

/* ------------------------------------------------------------------ */
/* Floating point                                                      */
/* ------------------------------------------------------------------ */

// Record exception flags; an unmasked one raises #XF before the destination is written.
static void sse_raise(cpu_t *c, uint32_t x)
{
    if (!x) return;
    c->mxcsr |= x;
    if (x & ~(c->mxcsr >> 7) & 0x3Fu) cpu_fault(c, (c->cr4 & CR4_OSXMMEXCPT) ? EXC_XF : EXC_UD, 0);
}

static bool s_nan(uint32_t v)  { return (v & 0x7FFFFFFFu) > 0x7F800000u; }
static bool s_snan(uint32_t v) { return s_nan(v) && !(v & 0x00400000u); }
static bool s_den(uint32_t v)  { return !(v & 0x7F800000u) && (v & 0x007FFFFFu); }
static bool d_nan(uint64_t v)  { return (v & 0x7FFFFFFFFFFFFFFFull) > 0x7FF0000000000000ull; }
static bool d_snan(uint64_t v) { return d_nan(v) && !(v & 0x0008000000000000ull); }
static bool d_den(uint64_t v)  { return !(v & 0x7FF0000000000000ull) && (v & 0x000FFFFFFFFFFFFFull); }

static bool l_nan (const v128 *v, int i, bool dbl) { return dbl ? d_nan(v->q[i])  : s_nan(v->d[i]); }
static bool l_snan(const v128 *v, int i, bool dbl) { return dbl ? d_snan(v->q[i]) : s_snan(v->d[i]); }
static bool l_den (const v128 *v, int i, bool dbl) { return dbl ? d_den(v->q[i])  : s_den(v->d[i]); }
static bool l_zero(const v128 *v, int i, bool dbl) { return dbl ? !(v->q[i] << 1) : !(v->d[i] << 1); }
static void l_flush(v128 *v, int i, bool dbl)      { if (dbl) v->q[i] &= 1ull << 63; else v->d[i] &= 1u << 31; }

static void daz(const cpu_t *c, v128 *v, int n, bool dbl)
{
    if (c->mxcsr & MX_DAZ) for (int i = 0; i < n; i++) if (l_den(v, i, dbl)) l_flush(v, i, dbl);
}

// Some lane may be a NaN / a denormal (all lanes looked at, also the ones a scalar form ignores).
static bool any_nan(v128 v, bool dbl)
{
    return dbl ? vminvq_u32(vreinterpretq_u32_u64(vceqq_f64(v.f64, v.f64))) == 0 : vminvq_u32(vceqq_f32(v.f32, v.f32)) == 0;
}
static bool any_small(v128 v, bool dbl)     // exponent field 0: zero or denormal
{
    return dbl ? vmaxvq_u32(vreinterpretq_u32_u64(vceqzq_u64(vandq_u64(v.u64, vdupq_n_u64(0x7FF0000000000000ull))))) != 0
               : vmaxvq_u32(vceqzq_u32(vandq_u32(v.u32, vdupq_n_u32(0x7F800000u)))) != 0;
}

// The host instruction runs inside one asm statement together with the FPCR/FPSR accesses, so the
// compiler can't move it. x86 rounding (nearest, down, up, zero) -> ARM RMode (nearest, up, down, zero).
static uint64_t host_fpcr(const cpu_t *c)
{
    static const uint8_t rm[4] = { 0, 2, 1, 3 };
    return (uint64_t)rm[(c->mxcsr >> 13) & 3u] << 22;
}
static uint32_t x86_flags(uint64_t fpsr)
{
    return (uint32_t)((fpsr & 1) | (fpsr & 2) << 1 | (fpsr & 4) << 1 | (fpsr & 8) << 1 | (fpsr & 16) << 1);
}
#define HOST_FP(ins, r, a, s, cr, sr) do { uint64_t old_;                                     \
    __asm__ volatile("mrs %2, fpcr\n\tmsr fpcr, %5\n\tmsr fpsr, xzr\n\t" ins                  \
                     "\n\tmrs %1, fpsr\n\tmsr fpcr, %2"                                        \
                     : "=&w"(r), "=&r"(sr), "=&r"(old_) : "w"(a), "w"(s), "r"(cr)); } while (0)

static v128 host_arith(uint8_t op, bool dbl, int n, v128 a, v128 s, uint64_t cr, uint64_t *sr)
{
    v128 r = zero128();
#define ARITH(mn) \
    if (dbl) { if (n == 1) HOST_FP(mn " %d0, %d3, %d4", r.f64, a.f64, s.f64, cr, *sr);           \
               else        HOST_FP(mn " %0.2d, %3.2d, %4.2d", r.f64, a.f64, s.f64, cr, *sr); }   \
    else     { if (n == 1) HOST_FP(mn " %s0, %s3, %s4", r.f32, a.f32, s.f32, cr, *sr);           \
               else        HOST_FP(mn " %0.4s, %3.4s, %4.4s", r.f32, a.f32, s.f32, cr, *sr); }
    switch (op) {
    case 0x58: ARITH("fadd"); break;
    case 0x59: ARITH("fmul"); break;
    case 0x5C: ARITH("fsub"); break;
    case 0x5E: ARITH("fdiv"); break;
    default:   // 0x51
        if (dbl) { if (n == 1) HOST_FP("fsqrt %d0, %d4", r.f64, a.f64, s.f64, cr, *sr);
                   else        HOST_FP("fsqrt %0.2d, %4.2d", r.f64, a.f64, s.f64, cr, *sr); }
        else     { if (n == 1) HOST_FP("fsqrt %s0, %s4", r.f32, a.f32, s.f32, cr, *sr);
                   else        HOST_FP("fsqrt %0.4s, %4.4s", r.f32, a.f32, s.f32, cr, *sr); }
        break;
    }
    return r;
}

// ARM signals underflow for results that are tiny before rounding, x86 for those tiny after it (with
// unlimited exponent range). They differ only when the result was rounded up to the smallest normal
// number: does x86 agree that lane i underflowed? Redone with the operand scaled up by 2^64.
static bool min_normal(const v128 *r, int i, bool dbl)
{
    return dbl ? (r->q[i] << 1) == 0x0020000000000000ull : (r->d[i] << 1) == 0x01000000u;
}
static bool tiny_after(uint8_t op, bool dbl, int i, const v128 *a, const v128 *s, uint64_t cr)
{
    if (op != 0x59 && op != 0x5E) return true;          // sums and roots are never tiny and inexact
    v128 x = zero128(), y = zero128(), r;
    uint64_t sr;
    if (dbl) {
        x.g[0] = a->g[i]; y.g[0] = s->g[i];
        if (op == 0x5E || fabs(x.g[0]) < fabs(y.g[0])) x.g[0] *= 0x1p64; else y.g[0] *= 0x1p64;
        r = host_arith(op, true, 1, x, y, cr, &sr);
        return fabs(r.g[0]) < 0x1p-958;                 // 2^-1022 * 2^64
    }
    x.f[0] = a->f[i]; y.f[0] = s->f[i];
    if (op == 0x5E || fabsf(x.f[0]) < fabsf(y.f[0])) x.f[0] *= 0x1p64f; else y.f[0] *= 0x1p64f;
    r = host_arith(op, false, 1, x, y, cr, &sr);
    return fabsf(r.f[0]) < 0x1p-62f;                    // 2^-126 * 2^64
}

// ADD MUL SUB DIV SQRT on n lanes; returns the result lanes (others 0).
static v128 fp_arith(cpu_t *c, uint8_t op, bool dbl, int n, v128 a, v128 s)
{
    daz(c, &a, n, dbl); daz(c, &s, n, dbl);
    uint64_t sr;
    v128 r = host_arith(op, dbl, n, a, s, host_fpcr(c), &sr);
    uint32_t x = x86_flags(sr);
    bool one = op == 0x51;                              // SQRT has only the source
    if (any_nan(r, dbl)) {
        for (int i = 0; i < n; i++) {
            if (!l_nan(&r, i, dbl)) continue;
            // The first operand's NaN wins, then the second's (made quiet); else the default NaN, negative.
            const v128 *p = !one && l_nan(&a, i, dbl) ? &a : l_nan(&s, i, dbl) ? &s : NULL;
            if (dbl) r.q[i] = p ? p->q[i] | 0x0008000000000000ull : 0xFFF8000000000000ull;
            else     r.d[i] = p ? p->d[i] | 0x00400000u : 0xFFC00000u;
        }
    }
    if (any_small(s, dbl) || (!one && any_small(a, dbl)))
        for (int i = 0; i < n; i++) {
            if (l_nan(&r, i, dbl) || (op == 0x5E && l_zero(&s, i, dbl))) continue;   // IE and ZE come first
            if (l_den(&s, i, dbl) || (!one && l_den(&a, i, dbl))) x |= X_DE;
        }
    if (x & X_UE) {
        bool ue = false;
        for (int i = 0; i < n && !ue; i++)
            ue = l_den(&r, i, dbl) || (l_zero(&r, i, dbl) && !l_zero(&a, i, dbl) && !l_zero(&s, i, dbl)) ||
                 (min_normal(&r, i, dbl) && tiny_after(op, dbl, i, &a, &s, host_fpcr(c)));
        if (!ue) x &= ~(uint32_t)X_UE;
    }
    if ((c->mxcsr & (MX_FTZ | 0x800u)) == (MX_FTZ | 0x800u))      // flush to zero (underflow masked)
        for (int i = 0; i < n; i++) if (l_den(&r, i, dbl)) { l_flush(&r, i, dbl); x |= X_UE | X_PE; }
    sse_raise(c, x);
    return r;
}

// Flags of a compare-like operation: IE for a signaling NaN (or any NaN), DE for a denormal.
static uint32_t cmp_flags(const v128 *a, const v128 *s, int n, bool dbl, bool any_nan_ie)
{
    if (!any_nan(*a, dbl) && !any_nan(*s, dbl) && !any_small(*a, dbl) && !any_small(*s, dbl)) return 0;
    uint32_t x = 0;
    for (int i = 0; i < n; i++) {
        bool nan = l_nan(a, i, dbl) || l_nan(s, i, dbl);
        if (l_snan(a, i, dbl) || l_snan(s, i, dbl) || (nan && any_nan_ie)) x |= X_IE;
        else if (!nan && (l_den(a, i, dbl) || l_den(s, i, dbl))) x |= X_DE;
    }
    return x;
}

static v128 fp_minmax(cpu_t *c, bool max, bool dbl, int n, v128 a, v128 s)
{
    daz(c, &a, n, dbl); daz(c, &s, n, dbl);
    v128 r;                                             // the source when equal or unordered
    if (dbl) r.f64 = vbslq_f64(max ? vcgtq_f64(a.f64, s.f64) : vcltq_f64(a.f64, s.f64), a.f64, s.f64);
    else     r.f32 = vbslq_f32(max ? vcgtq_f32(a.f32, s.f32) : vcltq_f32(a.f32, s.f32), a.f32, s.f32);
    sse_raise(c, cmp_flags(&a, &s, n, dbl, true));
    return r;
}

static v128 fp_cmp(cpu_t *c, int pred, bool dbl, int n, v128 a, v128 s)
{
    daz(c, &a, n, dbl); daz(c, &s, n, dbl);
    v128 r;
    if (dbl) {
        uint64x2_t ord = vandq_u64(vceqq_f64(a.f64, a.f64), vceqq_f64(s.f64, s.f64));
        switch (pred & 3) {
        case 0:  r.u64 = vceqq_f64(a.f64, s.f64); break;
        case 1:  r.u64 = vcltq_f64(a.f64, s.f64); break;
        case 2:  r.u64 = vcleq_f64(a.f64, s.f64); break;
        default: r.u32 = vmvnq_u32(vreinterpretq_u32_u64(ord)); break;
        }
    } else {
        uint32x4_t ord = vandq_u32(vceqq_f32(a.f32, a.f32), vceqq_f32(s.f32, s.f32));
        switch (pred & 3) {
        case 0:  r.u32 = vceqq_f32(a.f32, s.f32); break;
        case 1:  r.u32 = vcltq_f32(a.f32, s.f32); break;
        case 2:  r.u32 = vcleq_f32(a.f32, s.f32); break;
        default: r.u32 = vmvnq_u32(ord); break;
        }
    }
    if (pred & 4) r.u8 = vmvnq_u8(r.u8);
    int k = pred & 3;
    sse_raise(c, cmp_flags(&a, &s, n, dbl, k == 1 || k == 2));   // LT/LE signal for quiet NaNs too
    return r;
}

static void fp_comis(cpu_t *c, bool signal, bool dbl, v128 a, v128 s)
{
    daz(c, &a, 1, dbl); daz(c, &s, 1, dbl);
    bool un = l_nan(&a, 0, dbl) || l_nan(&s, 0, dbl);
    double x = dbl ? a.g[0] : (double)a.f[0], y = dbl ? s.g[0] : (double)s.f[0];
    uint32_t e = 0;                                     // (only lane 0 matters here)
    if (l_snan(&a, 0, dbl) || l_snan(&s, 0, dbl) || (un && signal)) e = X_IE;
    else if (!un && (l_den(&a, 0, dbl) || l_den(&s, 0, dbl))) e = X_DE;
    sse_raise(c, e);
    uint32_t f = un ? EFL_ZF | EFL_PF | EFL_CF : x < y ? EFL_CF : x == y ? EFL_ZF : 0;
    c->eflags = (cpu_calc_flags(c) & ~(EFL_CF | EFL_PF | EFL_AF | EFL_ZF | EFL_SF | EFL_OF)) | f;
    c->cc_op = CC_OP_EFLAGS;
}

// Float to int32: out of range and NaN give 80000000h with IE.
static uint32_t to_int(const cpu_t *c, double v, bool trunc_, uint32_t *x)
{
    if ((c->mxcsr & MX_DAZ) && fabs(v) < 0x1p-1022) v = 0;
    double r;
    switch (trunc_ ? 3u : (c->mxcsr >> 13) & 3u) {
    case 0:  r = rint(v); break;                        // the host stays in round-to-nearest
    case 1:  r = floor(v); break;
    case 2:  r = ceil(v); break;
    default: r = trunc(v); break;
    }
    if (!(r >= -2147483648.0 && r <= 2147483647.0)) { *x |= X_IE; return 0x80000000u; }
    if (r != v) *x |= X_PE;
    return (uint32_t)(int32_t)r;
}
static double lane_in(const cpu_t *c, const v128 *s, int i, bool dbl)     // DAZ also for singles
{
    if (dbl) return s->g[i];
    return (c->mxcsr & MX_DAZ) && s_den(s->d[i]) ? 0.0 : (double)s->f[i];
}

static v128 to_ints(cpu_t *c, v128 s, bool dbl, int n, bool trunc_)
{
    v128 r = zero128();
    uint32_t x = 0;
    for (int i = 0; i < n; i++) r.d[i] = to_int(c, lane_in(c, &s, i, dbl), trunc_, &x);
    sse_raise(c, x);
    return r;
}

static v128 ints_to_ps(cpu_t *c, v128 s, int n)
{
    v128 r = zero128();
    uint64_t sr, cr = host_fpcr(c);
    if (n == 1)      HOST_FP("scvtf %s0, %s4", r.f32, s.f32, s.f32, cr, sr);
    else if (n == 2) HOST_FP("scvtf %0.2s, %4.2s", r.f32, s.f32, s.f32, cr, sr);
    else             HOST_FP("scvtf %0.4s, %4.4s", r.f32, s.f32, s.f32, cr, sr);
    sse_raise(c, x86_flags(sr));
    return r;
}

static v128 ps_to_pd(cpu_t *c, v128 s, int n)
{
    daz(c, &s, n, false);
    v128 r = zero128();
    uint64_t sr;
    if (n == 1) HOST_FP("fcvt %d0, %s4", r.f64, s.f32, s.f32, (uint64_t)0, sr);
    else        HOST_FP("fcvtl %0.2d, %4.2s", r.f64, s.f32, s.f32, (uint64_t)0, sr);
    uint32_t x = x86_flags(sr);
    for (int i = 0; i < n; i++) if (s_den(s.d[i])) x |= X_DE;
    sse_raise(c, x);
    return r;
}

static v128 pd_to_ps(cpu_t *c, v128 s, int n)
{
    daz(c, &s, n, true);
    v128 r = zero128();
    uint64_t sr, cr = host_fpcr(c);
    if (n == 1) HOST_FP("fcvt %s0, %d4", r.f32, s.f64, s.f64, cr, sr);
    else        HOST_FP("fcvtn %0.2s, %4.2d", r.f32, s.f64, s.f64, cr, sr);
    uint32_t x = x86_flags(sr);
    for (int i = 0; i < n; i++) if (d_den(s.q[i])) x |= X_DE;
    if (x & X_UE) {
        bool ue = false;                                // tiny after rounding (see tiny_after)
        for (int i = 0; i < n && !ue; i++) {
            ue = s_den(r.d[i]) || (l_zero(&r, i, false) && !l_zero(&s, i, true));
            if (!min_normal(&r, i, false)) continue;
            v128 y = zero128(), t;
            uint64_t sr2;
            y.g[0] = s.g[i] * 0x1p64;
            HOST_FP("fcvt %s0, %d4", t.f32, y.f64, y.f64, cr, sr2);
            ue = ue || fabsf(t.f[0]) < 0x1p-62f;
            (void)sr2;
        }
        if (!ue) x &= ~(uint32_t)X_UE;
    }
    if ((c->mxcsr & (MX_FTZ | 0x800u)) == (MX_FTZ | 0x800u))
        for (int i = 0; i < n; i++) if (s_den(r.d[i])) { l_flush(&r, i, false); x |= X_UE | X_PE; }
    sse_raise(c, x);
    return r;
}

// RCPPS / RSQRTPS: no exceptions, denormals count as zero, tiny results are flushed.
static uint32_t approx(uint32_t v, bool root)
{
    uint32_t sign = v & 0x80000000u;
    if (s_nan(v)) return v | 0x00400000u;
    if (!(v & 0x7F800000u)) return sign | 0x7F800000u;
    if (root && sign) return 0xFFC00000u;
    if ((v & 0x7FFFFFFFu) == 0x7F800000u) return sign;
    float f; memcpy(&f, &v, 4);
    f = root ? (float)(1.0 / sqrt((double)f)) : 1.0f / f;
    memcpy(&v, &f, 4);
    return s_den(v) ? sign : v;
}

static v128 merge(v128 a, v128 r, int n, bool dbl)      // the low n lanes of r over a
{
    if (dbl) { if (n == 1) { a.q[0] = r.q[0]; return a; } return r; }
    if (n == 1) { a.d[0] = r.d[0]; return a; }
    return r;
}

/* ------------------------------------------------------------------ */
/* 0F AE: FXSAVE, FXRSTOR, LDMXCSR, STMXCSR, fences                    */
/* ------------------------------------------------------------------ */

static uint32_t mxcsr_mask(const cpu_t *c) { return c->model >= CPU_PENTIUM_M ? 0xFFFFu : 0xFFBFu; }   // no DAZ on a Pentium III

static void group_ae(cpu_t *c, const insn_t *in, uint32_t lin)
{
    if (in->mod == 3) {
        if (in->reg == 7 || ((in->reg == 5 || in->reg == 6) && c->model >= CPU_PENTIUM_M)) return;   // SFENCE, LFENCE, MFENCE
        cpu_fault(c, EXC_UD, 0);
    }
    switch (in->reg) {
    case 0: case 1:
        if (c->cr0 & (CR0_EM | CR0_TS)) cpu_fault(c, EXC_NM, 0);
        aligned(c, lin);
        if (in->reg == 0) {
            uint8_t b[288];                             // bytes 288-511 are left alone, as on real CPUs
            fpu_fxsave(c, b);
            uint32_t m = mxcsr_mask(c);
            memcpy(b + 24, &c->mxcsr, 4); memcpy(b + 28, &m, 4);
            memcpy(b + 160, c->xmm, 128);
            cpu_probe_write(c, lin, 512);
            for (uint32_t i = 0; i < 288; i += 16) wr(c, lin + i, b + i, 16);
        } else {
            uint8_t b[288];
            for (uint32_t i = 0; i < 288; i += 16) rd(c, lin + i, b + i, 16);
            uint32_t m; memcpy(&m, b + 24, 4);
            if (m & ~mxcsr_mask(c)) cpu_fault(c, EXC_GP, 0);
            fpu_fxrstor(c, b);
            c->mxcsr = m;
            memcpy(c->xmm, b + 160, 128);
        }
        return;
    case 2: case 3:
        if ((c->cr0 & CR0_EM) || !(c->cr4 & CR4_OSFXSR)) cpu_fault(c, EXC_UD, 0);
        if (c->cr0 & CR0_TS) cpu_fault(c, EXC_NM, 0);
        if (in->reg == 3) { cpu_write_lin(c, lin, c->mxcsr, 4); return; }
        uint32_t v = cpu_read_lin(c, lin, 4);
        if (v & ~mxcsr_mask(c)) cpu_fault(c, EXC_GP, 0);
        c->mxcsr = v;
        return;
    case 7:                                             // CLFLUSH: no caches, but the address is checked
        if (c->model >= CPU_PENTIUM_M) { (void)cpu_read_lin(c, lin, 1); return; }
        break;
    default: break;
    }
    cpu_fault(c, EXC_UD, 0);
}

/* ------------------------------------------------------------------ */
/* Dispatch                                                            */
/* ------------------------------------------------------------------ */

static int prefix_of(const insn_t *in)
{
    return in->rep == 1 ? P_F3 : in->rep == 2 ? P_F2 : in->opsz66 ? P_66 : P_NONE;
}

bool simd_allowed(const cpu_t *c, const insn_t *in)
{
    int k = kind_of((uint8_t)in->opcode, prefix_of(in));
    return k != K_BAD && (k != K_SSE2 || c->model >= CPU_PENTIUM_M);
}

uint64_t simd_c_runs;

uint32_t simd_exec(cpu_t *c, const insn_t *in, uint32_t lin)
{
    simd_c_runs++;
    uint8_t op = (uint8_t)in->opcode;
    int p = prefix_of(in);
    if (!simd_allowed(c, in)) cpu_fault(c, EXC_UD, 0);
    if (op == 0xAE) { group_ae(c, in, lin); return 0; }
    if (op == 0xC3) {                                   // MOVNTI: an integer store
        if (in->mod == 3) cpu_fault(c, EXC_UD, 0);
        cpu_write_lin(c, lin, c->gpr[in->reg], 4);
        return 0;
    }

    // No prefix and an opcode from the MMX rows: MMX registers only.
    bool mmx = p == P_NONE && ((op >= 0x60 && op <= 0x7F) || op == 0xC4 || op == 0xC5 || op >= 0xD1);
    bool uses_mm = mmx || (op == 0xD6 && p >= P_F3) || ((op == 0x2A || op == 0x2C || op == 0x2D) && p <= P_66);
    if ((c->cr0 & CR0_EM) || (!mmx && !(c->cr4 & CR4_OSFXSR))) cpu_fault(c, EXC_UD, 0);
    if (c->cr0 & CR0_TS) cpu_fault(c, EXC_NM, 0);
    if (uses_mm) fpu_wait(c);                           // a pending x87 exception: #MF
    if (op == 0x77) { c->fpu_tw = 0xFFFF; return 0; }   // EMMS

    bool mem = in->mod != 3;
    int g = in->reg, e = in->rm;
    bool dbl = p == P_66 || p == P_F2, scalar = p >= P_F3;
    int n = scalar ? 1 : dbl ? 2 : 4;                   // lanes of the floating-point forms
    int bytes = scalar ? (dbl ? 8 : 4) : 16;
    v128 s, r;

// Source operand: an XMM register, or nb bytes of memory (zero-extended; 16-byte ones must be aligned).
#define XSRC(nb) do { if (!mem) s = xget(c, e); else { if ((nb) == 16) aligned(c, lin); s = zero128(); rd(c, lin, &s, (nb)); } } while (0)
#define NEED_MEM() do { if (!mem) cpu_fault(c, EXC_UD, 0); } while (0)
#define NEED_REG() do { if (mem) cpu_fault(c, EXC_UD, 0); } while (0)

    if (is_pint(op)) {
        if (mmx) {
            if (mem) { s = zero128(); rd(c, lin, &s, 8); } else s = mget(c, e);
            mmx_state(c);
            mset(c, g, pint(op, mget(c, g), s, true));
        } else {
            XSRC(16);
            xset(c, g, pint(op, xget(c, g), s, false));
        }
        return 0;
    }

    switch (op) {
    /* ---- moves ---- */
    case 0x10:                                          // MOVUPS MOVUPD MOVSS MOVSD
        if (mem) { s = zero128(); rd(c, lin, &s, bytes); xset(c, g, s); }
        else     xset(c, g, scalar ? merge(xget(c, g), xget(c, e), 1, dbl) : xget(c, e));
        return 0;
    case 0x11:
        s = xget(c, g);
        if (mem) wr(c, lin, &s, bytes);
        else     xset(c, e, scalar ? merge(xget(c, e), s, 1, dbl) : s);
        return 0;
    case 0x12:                                          // MOVLPS MOVLPD, MOVHLPS
        r = xget(c, g);
        if (mem) rd(c, lin, &r.q[0], 8);
        else { if (p == P_66) cpu_fault(c, EXC_UD, 0); r.q[0] = xget(c, e).q[1]; }
        xset(c, g, r);
        return 0;
    case 0x16:                                          // MOVHPS MOVHPD, MOVLHPS
        r = xget(c, g);
        if (mem) rd(c, lin, &r.q[1], 8);
        else { if (p == P_66) cpu_fault(c, EXC_UD, 0); r.q[1] = xget(c, e).q[0]; }
        xset(c, g, r);
        return 0;
    case 0x13: NEED_MEM(); s = xget(c, g); wr(c, lin, &s.q[0], 8); return 0;
    case 0x17: NEED_MEM(); s = xget(c, g); wr(c, lin, &s.q[1], 8); return 0;
    case 0x28: XSRC(16); xset(c, g, s); return 0;       // MOVAPS MOVAPD
    case 0x2B: NEED_MEM(); /* fall through */           // MOVNTPS MOVNTPD
    case 0x29:
        s = xget(c, g);
        if (mem) { aligned(c, lin); wr(c, lin, &s, 16); } else xset(c, e, s);
        return 0;
    case 0x6E: {                                        // MOVD mm/xmm, r/m32
        r = zero128();
        r.d[0] = mem ? cpu_read_lin(c, lin, 4) : c->gpr[e];
        if (mmx) { mmx_state(c); mset(c, g, r); } else xset(c, g, r);
        return 0;
    }
    case 0x7E:
        if (p == P_F3) {                                // MOVQ xmm, xmm/m64
            XSRC(8);
            s.q[1] = 0;
            xset(c, g, s);
            return 0;
        }
        s = mmx ? mget(c, g) : xget(c, g);              // MOVD r/m32, mm/xmm
        if (mem) cpu_write_lin(c, lin, s.d[0], 4); else c->gpr[e] = s.d[0];
        if (mmx) mmx_state(c);
        return 0;
    case 0x6F:                                          // MOVQ, MOVDQA, MOVDQU
        if (mmx) {
            if (mem) { s = zero128(); rd(c, lin, &s, 8); } else s = mget(c, e);
            mmx_state(c); mset(c, g, s);
            return 0;
        }
        if (mem) { if (p == P_66) aligned(c, lin); rd(c, lin, &s, 16); } else s = xget(c, e);
        xset(c, g, s);
        return 0;
    case 0x7F:
        if (mmx) {
            s = mget(c, g);
            if (mem) wr(c, lin, &s, 8);
            mmx_state(c);
            if (!mem) mset(c, e, s);
            return 0;
        }
        s = xget(c, g);
        if (mem) { if (p == P_66) aligned(c, lin); wr(c, lin, &s, 16); } else xset(c, e, s);
        return 0;
    case 0xD6:
        if (p == P_66) {                                // MOVQ xmm/m64, xmm
            s = xget(c, g);
            if (mem) wr(c, lin, &s, 8); else { s.q[1] = 0; xset(c, e, s); }
            return 0;
        }
        NEED_REG();
        if (p == P_F3) { s = mget(c, e); mmx_state(c); xset(c, g, s); }          // MOVQ2DQ
        else           { s = xget(c, e); mmx_state(c); mset(c, g, s); }          // MOVDQ2Q
        return 0;
    case 0xE7:                                          // MOVNTQ, MOVNTDQ
        NEED_MEM();
        if (mmx) { s = mget(c, g); wr(c, lin, &s, 8); mmx_state(c); }
        else     { s = xget(c, g); aligned(c, lin); wr(c, lin, &s, 16); }
        return 0;
    case 0xF7: {                                        // MASKMOVQ, MASKMOVDQU: bytes to [seg:edi]
        NEED_REG();
        v128 m = mmx ? mget(c, e) : xget(c, e);
        s = mmx ? mget(c, g) : xget(c, g);
        int seg = in->seg_override >= 0 ? in->seg_override : S_DS;
        uint32_t a = c->gpr[R_EDI];
        for (int i = 0; i < (mmx ? 8 : 16); i++)
            if (m.b[i] & 0x80) {
                uint32_t off = a + (uint32_t)i;
                cpu_write_lin(c, c->seg[seg].base + (in->addrsize == 2 ? (off & 0xFFFFu) : off), s.b[i], 1);
            }
        if (mmx) mmx_state(c);
        return 0;
    }

    /* ---- shuffles, inserts, masks ---- */
    case 0x14: case 0x15:                               // UNPCKLPS/PD, UNPCKHPS/PD
        XSRC(16);
        r = xget(c, g);
        if (dbl) r.u64 = op == 0x14 ? vzip1q_u64(r.u64, s.u64) : vzip2q_u64(r.u64, s.u64);
        else     r.u32 = op == 0x14 ? vzip1q_u32(r.u32, s.u32) : vzip2q_u32(r.u32, s.u32);
        xset(c, g, r);
        return 0;
    case 0xC6: {                                        // SHUFPS SHUFPD
        XSRC(16);
        v128 a = xget(c, g);
        uint32_t i = in->imm;
        if (dbl) { r.q[0] = a.q[i & 1]; r.q[1] = s.q[i >> 1 & 1]; }
        else     { r.d[0] = a.d[i & 3]; r.d[1] = a.d[i >> 2 & 3]; r.d[2] = s.d[i >> 4 & 3]; r.d[3] = s.d[i >> 6 & 3]; }
        xset(c, g, r);
        return 0;
    }
    case 0x70: {
        uint32_t i = in->imm;
        if (mmx) {                                      // PSHUFW
            if (mem) { s = zero128(); rd(c, lin, &s, 8); } else s = mget(c, e);
            r = zero128();
            for (int j = 0; j < 4; j++) r.w[j] = s.w[i >> (2 * j) & 3];
            mmx_state(c); mset(c, g, r);
            return 0;
        }
        XSRC(16);
        r = s;
        if (p == P_66)      for (int j = 0; j < 4; j++) r.d[j] = s.d[i >> (2 * j) & 3];
        else if (p == P_F2) for (int j = 0; j < 4; j++) r.w[j] = s.w[i >> (2 * j) & 3];
        else                for (int j = 0; j < 4; j++) r.w[4 + j] = s.w[4 + (i >> (2 * j) & 3)];
        xset(c, g, r);
        return 0;
    }
    case 0x71: case 0x72: case 0x73: {                  // shifts by an immediate, on the r/m register
        NEED_REG();
        uint32_t i = in->imm & 0xFFu;
        s = mmx ? mget(c, e) : xget(c, e);
        if (op == 0x73 && !mmx && (g == 3 || g == 7)) { // PSRLDQ PSLLDQ: bytes
            r = zero128();
            if (i < 16) { if (g == 3) memcpy(r.b, s.b + i, 16 - i); else memcpy(r.b + i, s.b, 16 - i); }
        } else {
            if ((g != 2 && g != 6 && g != 4) || (op == 0x73 && g == 4)) cpu_fault(c, EXC_UD, 0);
            r = shift_op(op == 0x71 ? 16 : op == 0x72 ? 32 : 64, g, s, i);
        }
        if (mmx) { mmx_state(c); mset(c, e, r); } else xset(c, e, r);
        return 0;
    }
    case 0xC4: {                                        // PINSRW
        uint16_t w = (uint16_t)(mem ? cpu_read_lin(c, lin, 2) : c->gpr[e]);
        r = mmx ? mget(c, g) : xget(c, g);
        r.w[in->imm & (mmx ? 3u : 7u)] = w;
        if (mmx) { mmx_state(c); mset(c, g, r); } else xset(c, g, r);
        return 0;
    }
    case 0xC5:                                          // PEXTRW
        NEED_REG();
        s = mmx ? mget(c, e) : xget(c, e);
        if (mmx) mmx_state(c);
        c->gpr[g] = s.w[in->imm & (mmx ? 3u : 7u)];
        return 0;
    case 0xD7: {                                        // PMOVMSKB
        NEED_REG();
        s = mmx ? mget(c, e) : xget(c, e);
        if (mmx) mmx_state(c);
        uint32_t m = 0;
        for (int i = 0; i < (mmx ? 8 : 16); i++) m |= (uint32_t)(s.b[i] >> 7) << i;
        c->gpr[g] = m;
        return 0;
    }
    case 0x50:                                          // MOVMSKPS MOVMSKPD
        NEED_REG();
        s = xget(c, e);
        c->gpr[g] = dbl ? (uint32_t)(s.q[0] >> 63 | (s.q[1] >> 63) << 1)
                        : s.d[0] >> 31 | (s.d[1] >> 31) << 1 | (s.d[2] >> 31) << 2 | (s.d[3] >> 31) << 3;
        return 0;

    /* ---- floating point ---- */
    case 0x54: case 0x55: case 0x56: case 0x57:
        XSRC(16);
        r = xget(c, g);
        r.u8 = op == 0x54 ? vandq_u8(r.u8, s.u8) : op == 0x55 ? vbicq_u8(s.u8, r.u8) :
               op == 0x56 ? vorrq_u8(r.u8, s.u8) : veorq_u8(r.u8, s.u8);
        xset(c, g, r);
        return 0;
    case 0x51: case 0x58: case 0x59: case 0x5C: case 0x5E: {
        XSRC(bytes);
        v128 a = xget(c, g);
        xset(c, g, merge(a, fp_arith(c, op, dbl, n, a, s), n, dbl));
        return 0;
    }
    case 0x5D: case 0x5F: {
        XSRC(bytes);
        v128 a = xget(c, g);
        xset(c, g, merge(a, fp_minmax(c, op == 0x5F, dbl, n, a, s), n, dbl));
        return 0;
    }
    case 0xC2: {
        XSRC(bytes);
        v128 a = xget(c, g);
        xset(c, g, merge(a, fp_cmp(c, (int)(in->imm & 7u), dbl, n, a, s), n, dbl));
        return 0;
    }
    case 0x52: case 0x53:
        XSRC(bytes);
        r = xget(c, g);
        for (int i = 0; i < n; i++) r.d[i] = approx(s.d[i], op == 0x52);
        xset(c, g, r);
        return 0;
    case 0x2E: case 0x2F:                               // UCOMISS/SD, COMISS/SD
        XSRC(dbl ? 8 : 4);
        fp_comis(c, op == 0x2F, dbl, xget(c, g), s);
        return 0;

    /* ---- conversions ---- */
    case 0x2A:
        if (scalar) {                                   // CVTSI2SS CVTSI2SD
            s = zero128();
            s.d[0] = mem ? cpu_read_lin(c, lin, 4) : c->gpr[e];
            if (dbl) { r = zero128(); r.g[0] = (double)(int32_t)s.d[0]; } else r = ints_to_ps(c, s, 1);
            xset(c, g, merge(xget(c, g), r, 1, dbl));
            return 0;
        }
        if (mem) { s = zero128(); rd(c, lin, &s, 8); } else s = mget(c, e);
        if (dbl) {                                      // CVTPI2PD (no MMX switch for a memory operand)
            if (!mem) mmx_state(c);
            r.g[0] = (double)(int32_t)s.d[0]; r.g[1] = (double)(int32_t)s.d[1];
            xset(c, g, r);
        } else {                                        // CVTPI2PS
            v128 a = xget(c, g);
            r = ints_to_ps(c, s, 2);
            mmx_state(c);
            a.q[0] = r.q[0];
            xset(c, g, a);
        }
        return 0;
    case 0x2C: case 0x2D:
        if (scalar) {                                   // CVT(T)SS2SI CVT(T)SD2SI
            XSRC(bytes);
            c->gpr[g] = to_ints(c, s, dbl, 1, op == 0x2C).d[0];
            return 0;
        }
        XSRC(dbl ? 16 : 8);                             // CVT(T)PS2PI CVT(T)PD2PI
        r = to_ints(c, s, dbl, 2, op == 0x2C);
        mmx_state(c);
        mset(c, g, r);
        return 0;
    case 0x5A:
        if (p == P_NONE)     { XSRC(8);  xset(c, g, ps_to_pd(c, s, 2)); }
        else if (p == P_66)  { XSRC(16); xset(c, g, pd_to_ps(c, s, 2)); }
        else if (p == P_F3)  { XSRC(4);  xset(c, g, merge(xget(c, g), ps_to_pd(c, s, 1), 1, true)); }
        else                 { XSRC(8);  xset(c, g, merge(xget(c, g), pd_to_ps(c, s, 1), 1, false)); }
        return 0;
    case 0x5B:                                          // CVTDQ2PS, CVTPS2DQ (66), CVTTPS2DQ (F3)
        XSRC(16);
        xset(c, g, p == P_NONE ? ints_to_ps(c, s, 4) : to_ints(c, s, false, 4, p == P_F3));
        return 0;
    case 0xE6:
        if (p == P_F3) {                                // CVTDQ2PD
            XSRC(8);
            r.g[0] = (double)(int32_t)s.d[0]; r.g[1] = (double)(int32_t)s.d[1];
        } else {                                        // CVTTPD2DQ (66), CVTPD2DQ (F2)
            XSRC(16);
            r = to_ints(c, s, true, 2, p == P_66);
        }
        xset(c, g, r);
        return 0;
    default:
        cpu_fault(c, EXC_UD, 0);
    }
}
