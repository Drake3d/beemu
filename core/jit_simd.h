/* MMX, SSE and SSE2 as NEON code. Included by jit.c only (it uses the translator's helpers).
 *
 * Every instruction has a complete C version (simd_exec). The code here does the ordinary case and
 * branches to that version, before anything has changed, for the rest:
 *   - MMX/SSE switched off (CR0.EM, CR0.TS, CR4.OSFXSR) or a pending x87 exception: looked at once per block,
 *   - a miss in the fast TLB, a misaligned 16-byte operand,
 *   - floating point: denormal, infinite or NaN operands or results, results near the underflow limit,
 *     and, for operations that may round, an MXCSR other than round to nearest with everything masked,
 *     no DAZ or FTZ; also an inexact result while PE isn't set yet.
 * Within these limits the host's result is x86's and no MXCSR flag changes.
 *
 * cpu_t always has the current registers. Within a block, those loaded or written before are also in
 * v20 + r (c->vx: XMM r, c->vm: MMX r; one or the other), so only the first use loads them. Calls into
 * C lose the V registers: bl_to() forgets them all, cold code loads them again (simd_reload).
 * v0..v7 and v16..v19 are scratch within one instruction: v0 = destination operand, v1 = source
 * operand, v2 = result. */
#define SIMD_CR0   1u      // CR0.EM and TS are clear
#define SIMD_SSE   2u      // CR4.OSFXSR is set
#define SIMD_MMX   4u      // no x87 exception pending, TOP = 0, all tags valid

#define OFF_CR4      ((uint32_t)offsetof(cpu_t, cr4))
#define OFF_MXCSR    ((uint32_t)offsetof(cpu_t, mxcsr))
#define OFF_XMM(r)   ((uint32_t)(offsetof(cpu_t, xmm) + 16u * (unsigned)(r)))

enum { VA = 0, VS = 1, VR = 2, V3 = 3, V4 = 4, V5 = 5, VK = 6, VF = 7, V16 = 16, V17 = 17, V19 = 19, VREG = 20 };

typedef struct {
    ctx_t        *c;
    const insn_t *in;
    slowlist_t   *sl;
    int           ea;      // register with the linear address of the memory operand
    bool          mmx;
} sctx_t;

static void s_guard(sctx_t *s, bool sse, bool mmx)
{
    ctx_t *c = s->c;
    if (!(c->simd & SIMD_CR0)) {
        ld(c, T0, OFF_CR0);
        emit(c, a64_enc_ubfx(T0, T0, 2, 2));
        x_slow(c, s->sl, a64_enc_cbnz_w(T0, 0));
        c->simd |= SIMD_CR0;
    }
    if (sse && !(c->simd & SIMD_SSE)) {
        ld(c, T0, OFF_CR4);
        emit(c, a64_enc_ubfx(T0, T0, 9, 1));
        x_slow(c, s->sl, a64_enc_cbz_w(T0, 0));
        c->simd |= SIMD_SSE;
    }
    if (mmx && !(c->simd & SIMD_MMX)) {
        emit(c, a64_enc_ldrh(T0, R_CPU, OFF_FPU_SW));
        emit(c, a64_enc_ubfx(T0, T0, 7, 1));
        x_slow(c, s->sl, a64_enc_cbnz_w(T0, 0));
    }
}

// The instruction can no longer fail: switch the x87 unit to MMX.
static void s_mmx_state(sctx_t *s)
{
    ctx_t *c = s->c;
    if (c->simd & SIMD_MMX) return;
    emit(c, a64_enc_ldrh(T0, R_CPU, OFF_FPU_SW));
    emit(c, a64_enc_movz(T1, 0x3800, 0));
    emit(c, a64_enc_alu(A64_OP_BIC, T0, T0, T1));
    emit(c, a64_enc_strh(T0, R_CPU, OFF_FPU_SW));
    emit(c, a64_enc_strh(A64_ZR, R_CPU, OFF_FPU_TW));
    c->simd |= SIMD_MMX;
}

/* ---- operands ---- */
static void s_mov8(ctx_t *c, int vd, int vn) { emit(c, a64_enc_v3(A64_V_ORR, 0, 0, vd, vn, vn)); }    // 64 bits, the rest 0

static void s_mm_addr(ctx_t *c, int r) { emit(c, a64_enc_add_x_imm(T1, R_CPU, OFF_ST + 10u * (unsigned)r)); }

static void s_have_x(ctx_t *c, int r)                        // XMM r is in v20 + r from here on
{
    if (c->vx >> r & 1) return;
    emit(c, a64_enc_vldst(false, 16, VREG + r, R_CPU, OFF_XMM(r)));
    c->vx |= (uint8_t)(1u << r);
    c->vm &= (uint8_t)~(1u << r);
}
static void s_ldx(ctx_t *c, int v, int r) { s_have_x(c, r); emit(c, a64_enc_vmov(v, VREG + r)); }
static void s_stx(ctx_t *c, int v, int r, int n)             // the low n bytes; the rest of the register stays
{
    if (n == 16) {
        emit(c, a64_enc_vmov(VREG + r, v));
        c->vx |= (uint8_t)(1u << r);
        c->vm &= (uint8_t)~(1u << r);
    } else {
        s_have_x(c, r);
        emit(c, a64_enc_vins(n == 8 ? 3 : 2, VREG + r, 0, v, 0));
    }
    emit(c, a64_enc_vldst(true, 16, VREG + r, R_CPU, OFF_XMM(r)));
}

static void s_ldm(ctx_t *c, int v, int r)
{
    if (!(c->vm >> r & 1)) {
        s_mm_addr(c, r);
        emit(c, a64_enc_vldst(false, 8, VREG + r, T1, 0));
        c->vm |= (uint8_t)(1u << r);
        c->vx &= (uint8_t)~(1u << r);
    }
    emit(c, a64_enc_vmov(v, VREG + r));
}
static void s_stm(ctx_t *c, int v, int r)                    // the exponent field becomes all ones
{
    s_mov8(c, VREG + r, v);
    c->vm |= (uint8_t)(1u << r);
    c->vx &= (uint8_t)~(1u << r);
    s_mm_addr(c, r);
    emit(c, a64_enc_movz(T0, 0xFFFF, 0));
    emit(c, a64_enc_vldst(true, 8, VREG + r, T1, 0));
    emit(c, a64_enc_strh(T0, T1, 8));
}

// In cold code, after a call: what the block goes on with.
static void simd_reload(ctx_t *c, const cold_t *k)
{
    for (int r = 0; r < 8; r++) {
        if (k->vx >> r & 1) emit(c, a64_enc_vldst(false, 16, VREG + r, R_CPU, OFF_XMM(r)));
        if (k->vm >> r & 1) { s_mm_addr(c, r); emit(c, a64_enc_vldst(false, 8, VREG + r, T1, 0)); }
    }
}

// Check the n bytes at the memory operand; x11 = addend for the access that follows.
static void s_lookup(sctx_t *s, int n, bool align, bool write)
{
    ctx_t *c = s->c;
    if (align) {
        emit(c, a64_enc_ubfx(T0, s->ea, 0, 4));
        x_slow(c, s->sl, a64_enc_cbnz_w(T0, 0));
    }
    fixup_t miss[2];
    int k = ftlb_lookup(c, s->ea, n, write, miss);
    x_slow_add(c, s->sl, miss, k);
}
static void s_load(sctx_t *s, int v, int n, bool align)
{
    s_lookup(s, n, align, false);
    emit(s->c, a64_enc_vldst_uxtw(false, n, v, 11, s->ea));
}
static void s_store(sctx_t *s, int v, int n, bool align)
{
    s_lookup(s, n, align, true);
    emit(s->c, a64_enc_vldst_uxtw(true, n, v, 11, s->ea));
}

// The source operand: n bytes from memory, or the same part of a register.
static void s_src(sctx_t *s, int v, int n)
{
    if (s->in->mod != 3) s_load(s, v, n, n == 16);
    else if (s->mmx)     s_ldm(s->c, v, s->in->rm);
    else                 s_ldx(s->c, v, s->in->rm);
}
static void s_get(sctx_t *s, int v, int r) { if (s->mmx) s_ldm(s->c, v, r); else s_ldx(s->c, v, r); }
static void s_put(sctx_t *s, int v, int r)
{
    if (s->mmx) { s_mmx_state(s); s_stm(s->c, v, r); } else s_stx(s->c, v, r, 16);
}

/* ---- packed integers ---- */
// The ones that are a single NEON instruction, by opcode - 0x60.
typedef struct { uint32_t base; uint8_t size; } vop_t;
static const vop_t VOPS[0xA0] = {
#define V(op, b, sz) [(op) - 0x60] = { b, sz }
    V(0x60, A64_V_ZIP1, 0),   V(0x61, A64_V_ZIP1, 1),   V(0x62, A64_V_ZIP1, 2),   V(0x6C, A64_V_ZIP1, 3),
    V(0x68, A64_V_ZIP2, 0),   V(0x69, A64_V_ZIP2, 1),   V(0x6A, A64_V_ZIP2, 2),   V(0x6D, A64_V_ZIP2, 3),
    V(0x64, A64_V_CMGT, 0),   V(0x65, A64_V_CMGT, 1),   V(0x66, A64_V_CMGT, 2),
    V(0x74, A64_V_CMEQ, 0),   V(0x75, A64_V_CMEQ, 1),   V(0x76, A64_V_CMEQ, 2),
    V(0xD4, A64_V_ADD, 3),    V(0xD5, A64_V_MUL, 1),
    V(0xD8, A64_V_UQSUB, 0),  V(0xD9, A64_V_UQSUB, 1),  V(0xDC, A64_V_UQADD, 0),  V(0xDD, A64_V_UQADD, 1),
    V(0xDA, A64_V_UMIN, 0),   V(0xDE, A64_V_UMAX, 0),   V(0xEA, A64_V_SMIN, 1),   V(0xEE, A64_V_SMAX, 1),
    V(0xDB, A64_V_AND, 0),    V(0xEB, A64_V_ORR, 0),    V(0xEF, A64_V_EOR, 0),    V(0xDF, A64_V_BIC, 0),
    V(0xE0, A64_V_URHADD, 0), V(0xE3, A64_V_URHADD, 1),
    V(0xE8, A64_V_SQSUB, 0),  V(0xE9, A64_V_SQSUB, 1),  V(0xEC, A64_V_SQADD, 0),  V(0xED, A64_V_SQADD, 1),
    V(0xF8, A64_V_SUB, 0),    V(0xF9, A64_V_SUB, 1),    V(0xFA, A64_V_SUB, 2),    V(0xFB, A64_V_SUB, 3),
    V(0xFC, A64_V_ADD, 0),    V(0xFD, A64_V_ADD, 1),    V(0xFE, A64_V_ADD, 2),
#undef V
};

// v2 = v0 op v1 for the packed integer instructions; false (nothing emitted) if `op` isn't one.
static bool s_pint(sctx_t *s, uint8_t op, bool dry)
{
    ctx_t *c = s->c;
    int q = !s->mmx;
#define E(w) do { if (dry) return true; emit(c, (w)); } while (0)
    if (op >= 0x60 && VOPS[op - 0x60].base) {
        const vop_t *v = &VOPS[op - 0x60];
        // 64-bit additions have no two-lane-less form; the upper half is dropped anyway.
        bool wide = q || v->size == 3;
        if (op == 0xDF) E(a64_enc_v3(v->base, wide, 0, VR, VS, VA));       // PANDN: ~dest & source
        else            E(a64_enc_v3(v->base, wide, v->size, VR, VA, VS));
        return true;
    }
    switch (op) {
    case 0x63: case 0x67: case 0x6B: {                       // PACKSSWB PACKUSWB PACKSSDW
        uint32_t b = op == 0x67 ? A64_V_SQXTUN : A64_V_SQXTN;
        int sz = op == 0x6B;
        if (s->mmx) {
            E(a64_enc_v3(A64_V_ZIP1, 1, 3, V3, VA, VS));
            E(a64_enc_v2(b, 0, sz, VR, V3));
        } else {
            E(a64_enc_v2(b, 0, sz, VR, VA));
            E(a64_enc_v2(b, 1, sz, VR, VS));
        }
        return true;
    }
    case 0xE4: case 0xE5: case 0xF5: {                       // PMULHUW PMULHW PMADDWD
        uint32_t b = op == 0xE4 ? A64_V_UMULL : A64_V_SMULL;
        E(a64_enc_v3(b, 0, 1, V3, VA, VS));
        E(a64_enc_v3(b, 1, 1, V4, VA, VS));
        E(op == 0xF5 ? a64_enc_v3(A64_V_ADDP, 1, 2, VR, V3, V4) : a64_enc_v3(A64_V_UZP2, 1, 1, VR, V3, V4));
        return true;
    }
    case 0xF4:                                               // PMULUDQ
        E(a64_enc_v2(A64_V_XTN, 0, 2, V3, VA));
        E(a64_enc_v2(A64_V_XTN, 0, 2, V4, VS));
        E(a64_enc_v3(A64_V_UMULL, 0, 2, VR, V3, V4));
        return true;
    case 0xF6:                                               // PSADBW
        E(a64_enc_v3(A64_V_UABD, 1, 0, VR, VA, VS));
        for (int i = 0; i < 3; i++) E(a64_enc_v2(A64_V_UADDLP, 1, i, VR, VR));
        return true;
    case 0xD1: case 0xD2: case 0xD3: case 0xE1: case 0xE2: case 0xF1: case 0xF2: case 0xF3: {   // shifts by a register
        int size = op & 3, width = 8 << size;
        bool left = op >= 0xF0, sra = (op & 0xF0) == 0xE0;
        E(a64_enc_fmov_xd(T0, VS));                          // a 64-bit count; too big: all bits go
        emit(c, a64_enc_movz(T1, (uint16_t)(sra ? width - 1 : width), 0));
        emit(c, a64_enc_cmp_x(T0, T1));
        emit(c, a64_enc_csel(T0, T0, T1, A64_LO));
        if (!left) emit(c, a64_enc_alu(A64_OP_SUB, T0, A64_ZR, T0));
        emit(c, a64_enc_vdup_r(1, size, V3, T0));            // (each lane's low byte counts)
        emit(c, a64_enc_v3(sra ? A64_V_SSHL : A64_V_USHL, 1, size, VR, VA, V3));
        return true;
    }
    default: return false;
    }
#undef E
}

// Shifts by an immediate (0F 71/72/73). kind: 2 logical right, 4 arithmetic right, 6 left.
static void s_shift_imm(ctx_t *c, int size, int kind, int n)
{
    int width = 8 << size;
    if (kind == 4 && n > width) n = width;
    if (n == 0)                         emit(c, a64_enc_vmov(VR, VS));
    else if (kind == 4)                 emit(c, a64_enc_vshr(A64_V_SSHR, 1, size, VR, VS, n));
    else if (n >= width)                emit(c, a64_enc_vzero(VR));
    else if (kind == 2)                 emit(c, a64_enc_vshr(A64_V_USHR, 1, size, VR, VS, n));
    else                                emit(c, a64_enc_vshl(A64_V_SHL, 1, size, VR, VS, n));
}

/* ---- floating point checks ----
 * With t = value << 1 (the sign gone), K = 2^24 - 1 (double: 2^53 - 1) and unsigned lanes:
 *   t - 1 > K    zero (wraps around) or a normal number above the smallest one
 *   ~t > K       neither infinite nor NaN
 * V19 collects the lanes that pass. (Turning away the smallest normal number is needed for results,
 * see tiny_after() in simd.c, and harmless for operands.) */
static void s_check_begin(ctx_t *c, int size)
{
    emit(c, a64_enc_vones(VF));
    emit(c, a64_enc_vshr(A64_V_USHR, 1, size, VK, VF, size == 3 ? 11 : 8));
    emit(c, a64_enc_vmov(V19, VF));
}
static void s_check_and(ctx_t *c, int size, int t)
{
    emit(c, a64_enc_v3(A64_V_CMHI, 1, size, t, t, VK));
    emit(c, a64_enc_v3(A64_V_AND, 1, 0, V19, V19, t));
}
// Zero or normal. zero: also leave a mask of the zero lanes in that register (or -1).
static void s_check_operand(ctx_t *c, int size, int v, int zero)
{
    emit(c, a64_enc_vshl(A64_V_SHL, 1, size, V3, v, 1));
    if (zero >= 0) emit(c, a64_enc_v2(A64_V_CMEQ0, 1, size, zero, V3));
    emit(c, a64_enc_v3(A64_V_ADD, 1, size, V3, V3, VF));
    s_check_and(c, size, V3);
}
static void s_check_finite(ctx_t *c, int size, int v)
{
    emit(c, a64_enc_vshl(A64_V_SHL, 1, size, V3, v, 1));
    emit(c, a64_enc_v2(A64_V_NOT, 1, 0, V3, V3));
    s_check_and(c, size, V3);
}
// A result that isn't zero although no lane of the mask `zero_ok` says it may be: underflow.
static void s_check_zero(ctx_t *c, int size, int v, int zero_ok)
{
    emit(c, a64_enc_vshl(A64_V_SHL, 1, size, V3, v, 1));
    emit(c, a64_enc_v2(A64_V_CMEQ0, 1, size, V3, V3));
    emit(c, a64_enc_v3(A64_V_BIC, 1, 0, V3, V3, zero_ok));
    emit(c, a64_enc_v3(A64_V_BIC, 1, 0, V19, V19, V3));
}
// Branch to the C version unless every lane (scalar: the lowest) passed.
static void s_check_end(sctx_t *s, bool scalar)
{
    ctx_t *c = s->c;
    if (!scalar) emit(c, a64_enc_v2(A64_V_UMINV, 1, 2, V19, V19));
    emit(c, a64_enc_fmov_ws(T0, V19));
    x_slow(c, s->sl, a64_enc_cbz_w(T0, 0));
}
// MXCSR as described at the top, for the operations that may round. While PE is clear the host's own
// inexact flag tells: s_round_begin before the operation, s_round_end after it. The flag isn't cleared
// first (slow): if it is left over from something else, the C version runs once and clears it.
enum { W_MX = 13 };
static void s_round_begin(sctx_t *s)
{
    ctx_t *c = s->c;
    ld(c, W_MX, OFF_MXCSR);
    emit(c, a64_enc_ubfx(T0, W_MX, 6, 10));                  // DAZ, the masks, RC, FTZ
    emit(c, a64_enc_cmp_imm(T0, 0x1F80 >> 6));
    x_slow(c, s->sl, a64_enc_bcond(A64_NE, 0));
    emit(c, a64_enc_ubfx(W_MX, W_MX, 5, 1));                 // PE
}
static void s_round_end(sctx_t *s)
{
    ctx_t *c = s->c;
    fixup_t f = branch_fwd(c, a64_enc_cbnz_w(W_MX, 0));
    emit(c, a64_enc_mrs_fpsr(T0));
    emit(c, a64_enc_ubfx(T0, T0, 4, 1));                     // IXC
    x_slow(c, s->sl, a64_enc_cbnz_w(T0, 0));
    patch_here(c, f);
}

// ADD MUL SUB DIV SQRT. n = bytes of the operand (4, 8: scalar).
static void s_arith(sctx_t *s, uint8_t op, bool dbl, bool scalar)
{
    ctx_t *c = s->c;
    int size = dbl ? 3 : 2, n = scalar ? 1 << size : 16, g = s->in->reg;
    s_round_begin(s);
    s_src(s, VS, n);
    bool one = op == 0x51;
    if (!one) s_ldx(c, VA, g);
    static const uint32_t VF3[8] = { A64_V_FADD, A64_V_FMUL, 0, 0, A64_V_FSUB, 0, A64_V_FDIV, 0 };
    static const uint32_t SF3[8] = { A64_F_ADD, A64_F_MUL, 0, 0, A64_F_SUB, 0, A64_F_DIV, 0 };
    if (scalar) emit(c, one ? a64_enc_f(A64_F_SQRT, dbl, VR, VS, 0) : a64_enc_f(SF3[op & 7], dbl, VR, VA, VS));
    else        emit(c, one ? a64_enc_v2(A64_V_FSQRT, 1, dbl, VR, VS) : a64_enc_v3(VF3[op & 7], 1, dbl, VR, VA, VS));
    s_round_end(s);
    bool under = op == 0x59 || op == 0x5E;                   // can underflow
    s_check_begin(c, size);
    s_check_operand(c, size, VS, op == 0x59 ? V17 : -1);
    if (!one) s_check_operand(c, size, VA, under ? V16 : -1);
    s_check_finite(c, size, VR);
    if (under) {
        s_check_operand(c, size, VR, -1);
        if (op == 0x59) emit(c, a64_enc_v3(A64_V_ORR, 1, 0, V16, V16, V17));
        s_check_zero(c, size, VR, V16);
    }
    s_check_end(s, scalar);
    s_stx(c, VR, g, n);
}

static void s_minmax(sctx_t *s, bool max, bool dbl, bool scalar)
{
    ctx_t *c = s->c;
    int size = dbl ? 3 : 2, n = scalar ? 1 << size : 16, g = s->in->reg;
    s_src(s, VS, n);
    s_ldx(c, VA, g);
    int x = max ? VA : VS, y = max ? VS : VA;
    emit(c, a64_enc_v3(A64_V_FCMGT, 1, dbl, VR, x, y));      // take the destination
    emit(c, a64_enc_v3(A64_V_FCMGE, 1, dbl, V4, y, x));
    s_check_begin(c, size);
    s_check_operand(c, size, VS, -1);
    s_check_operand(c, size, VA, -1);
    emit(c, a64_enc_v3(A64_V_ORR, 1, 0, V4, V4, VR));        // ordered: no NaN
    emit(c, a64_enc_v3(A64_V_AND, 1, 0, V19, V19, V4));
    s_check_end(s, scalar);
    emit(c, a64_enc_v3(A64_V_BSL, 1, 0, VR, VA, VS));
    s_stx(c, VR, g, n);
}

static void s_cmp(sctx_t *s, int pred, bool dbl, bool scalar)
{
    ctx_t *c = s->c;
    int size = dbl ? 3 : 2, n = scalar ? 1 << size : 16, g = s->in->reg;
    s_src(s, VS, n);
    s_ldx(c, VA, g);
    s_check_begin(c, size);
    s_check_operand(c, size, VS, -1);
    s_check_operand(c, size, VA, -1);
    emit(c, a64_enc_v3(A64_V_FCMGE, 1, dbl, V4, VS, VA));
    emit(c, a64_enc_v3(A64_V_FCMGT, 1, dbl, V5, VA, VS));
    emit(c, a64_enc_v3(A64_V_ORR, 1, 0, V5, V5, V4));
    emit(c, a64_enc_v3(A64_V_AND, 1, 0, V19, V19, V5));
    s_check_end(s, scalar);
    switch (pred & 3) {                                      // (everything is ordered from here on)
    case 0:  emit(c, a64_enc_v3(A64_V_FCMEQ, 1, dbl, VR, VA, VS)); break;
    case 1:  emit(c, a64_enc_v3(A64_V_FCMGT, 1, dbl, VR, VS, VA)); break;
    case 2:  emit(c, a64_enc_vmov(VR, V4)); break;
    default: emit(c, a64_enc_vzero(VR)); break;
    }
    if (pred & 4) emit(c, a64_enc_v2(A64_V_NOT, 1, 0, VR, VR));
    s_stx(c, VR, g, n);
}

// (U)COMISS/SD: ZF PF CF from the comparison, the other flags 0. The ARM flags stay usable.
static void s_comis(sctx_t *s, bool dbl)
{
    ctx_t *c = s->c;
    int size = dbl ? 3 : 2, n = 1 << size;
    s_src(s, VS, n);
    s_ldx(c, VA, s->in->reg);
    s_check_begin(c, size);
    s_check_operand(c, size, VS, -1);
    s_check_operand(c, size, VA, -1);
    s_check_end(s, true);
    emit(c, a64_enc_fcmp(dbl, VA, VS));
    x_slow(c, s->sl, a64_enc_bcond(A64_VS, 0));              // unordered
    ld(c, 0, OFF_EFLAGS);
    emit(c, a64_enc_movz(T1, EFL_CF | EFL_PF | EFL_AF | EFL_ZF | EFL_SF | EFL_OF, 0));
    emit(c, a64_enc_alu(A64_OP_BIC, 0, 0, T1));
    emit(c, a64_enc_cset(T0, A64_LO));
    emit(c, a64_enc_cset(T1, A64_EQ));
    emit(c, a64_enc_alu(A64_OP_ORR, 0, 0, T0));
    emit(c, a64_enc_alu_lsl(A64_OP_ORR, 0, 0, T1, 6));
    st(c, 0, OFF_EFLAGS);
    st(c, A64_ZR, OFF_CC_OP);
}
// After the C version of one: the ARM flags the code above leaves (C = !CF, Z = ZF).
static void simd_reload_nzcv(ctx_t *c)
{
    ld(c, 0, OFF_EFLAGS);
    emit(c, a64_enc_ubfx(T0, 0, 6, 1));
    emit(c, a64_enc_movz(T1, 1, 0));
    emit(c, a64_enc_alu(A64_OP_BIC, T1, T1, 0));
    emit(c, a64_enc_alu_lsl(A64_OP_ADD, T0, T1, T0, 1));
    emit(c, a64_enc_lsl_imm(T0, T0, 29));
    emit(c, a64_enc_msr_nzcv(T0));
}

/* ---- conversions ---- */
static bool s_convert(sctx_t *s, uint8_t op, int p)          // p: 0 none, 1 66, 2 F3, 3 F2
{
    ctx_t *c = s->c;
    const insn_t *in = s->in;
    int g = in->reg;
    bool dbl = p == 1 || p == 3, scalar = p >= 2, mem = in->mod != 3;
    switch (op) {
    case 0x2A: {                                             // CVTSI2SS CVTSI2SD
        if (!scalar) return false;
        s_guard(s, true, false);
        if (!dbl) s_round_begin(s);
        int r = T0;
        if (mem) { s_lookup(s, 4, false, false); emit(c, a64_enc_ldr_uxtw(4, T0, 11, s->ea)); } else r = HOST(in->rm);
        emit(c, a64_enc_f(A64_F_SCVTF, dbl, VR, r, 0));
        if (!dbl) s_round_end(s);
        s_stx(c, VR, g, dbl ? 8 : 4);
        return true;
    }
    case 0x2C: case 0x2D: {                                  // CVT(T)SS2SI CVT(T)SD2SI
        if (!scalar) return false;
        s_guard(s, true, false);
        s_round_begin(s);
        s_src(s, VS, dbl ? 8 : 4);
        emit(c, a64_enc_fcmp(dbl, VS, VS));
        x_slow(c, s->sl, a64_enc_bcond(A64_VS, 0));          // NaN
        emit(c, a64_enc_f(op == 0x2C ? A64_F_CVTZS : A64_F_CVTNS, dbl, T0, VS, 0));
        emit(c, a64_enc_mov_w(14, T0));
        s_round_end(s);
        emit(c, a64_enc_mov_w(T0, 14));
        emit(c, a64_enc_movz(T1, 0x8000, 1));                // out of range ends up at one of the limits
        emit(c, a64_enc_cmp_w(T0, T1));
        x_slow(c, s->sl, a64_enc_bcond(A64_EQ, 0));
        emit(c, a64_enc_sub_imm(T1, T1, 1));
        emit(c, a64_enc_cmp_w(T0, T1));
        x_slow(c, s->sl, a64_enc_bcond(A64_EQ, 0));
        mov(c, HOST(g), T0);
        return true;
    }
    case 0x5A: {
        bool narrow = dbl;                                   // PD2PS SD2SS, else PS2PD SS2SD
        int from = narrow ? 3 : 2, to = narrow ? 2 : 3;
        s_guard(s, true, false);
        if (narrow) s_round_begin(s);
        s_src(s, VS, scalar ? 1 << from : narrow ? 16 : 8);
        s_check_begin(c, from);
        s_check_operand(c, from, VS, V16);
        if (!scalar && !narrow) {                            // only two lanes come from the operand
            emit(c, a64_enc_vdup(1, 3, V19, V19, 0));
        }
        if (scalar) emit(c, a64_enc_f(narrow ? A64_F_TO_S : A64_F_TO_D, 0, VR, VS, 0));
        else        emit(c, a64_enc_v2(narrow ? A64_V_FCVTN : A64_V_FCVTL, 0, 1, VR, VS));
        if (narrow) s_round_end(s);
        s_check_finite(c, from, VS);
        if (!scalar && !narrow) emit(c, a64_enc_vdup(1, 3, V19, V19, 0));
        s_check_end(s, scalar);
        if (narrow) {                                        // the result may be out of range
            if (!scalar) emit(c, a64_enc_v2(A64_V_XTN, 0, 2, V16, V16));
            s_check_begin(c, to);
            s_check_finite(c, to, VR);
            s_check_operand(c, to, VR, -1);
            s_check_zero(c, to, VR, V16);
            if (!scalar) emit(c, a64_enc_vdup(1, 3, V19, V19, 0));
            s_check_end(s, scalar);
        }
        s_stx(c, VR, g, scalar ? 1 << to : 16);
        return true;
    }
    case 0x5B:                                               // CVTDQ2PS, CVTPS2DQ, CVTTPS2DQ
        s_guard(s, true, false);
        s_round_begin(s);
        s_src(s, VS, 16);
        if (p == 0) emit(c, a64_enc_v2(A64_V_SCVTF, 1, 0, VR, VS));
        else {
            emit(c, a64_enc_vmovi_top(V3, 0x4F));            // 2^31
            emit(c, a64_enc_v3(A64_V_FACGT, 1, 0, V19, V3, VS));
            s_check_end(s, false);
            emit(c, a64_enc_v2(p == 1 ? A64_V_FCVTNS : A64_V_FCVTZS, 1, 0, VR, VS));
        }
        s_round_end(s);
        s_stx(c, VR, g, 16);
        return true;
    case 0xE6:                                               // CVTDQ2PD
        if (p != 2) return false;
        s_guard(s, true, false);
        s_src(s, VS, 8);
        emit(c, a64_enc_vshl(A64_V_SSHLL, 0, 2, VR, VS, 0));
        emit(c, a64_enc_v2(A64_V_SCVTF, 1, 1, VR, VR));
        s_stx(c, VR, g, 16);
        return true;
    default: return false;
    }
}

/* ---- the rest ---- */
// Pick lanes of v1 by the 2-bit fields of an immediate: v2[to + i] = v1[from + field i].
static void s_pick(ctx_t *c, int size, uint32_t imm, int to, int from)
{
    for (int i = 0; i < 4; i++) emit(c, a64_enc_vins(size, VR, to + i, VS, from + (int)(imm >> (2 * i) & 3u)));
}

static bool s_other(sctx_t *s, uint8_t op, int p)
{
    ctx_t *c = s->c;
    const insn_t *in = s->in;
    int g = in->reg, e = in->rm;
    bool mem = in->mod != 3, mmx = s->mmx, dbl = p == 1 || p == 3, scalar = p >= 2;
    int n = scalar ? (dbl ? 8 : 4) : 16;
    uint32_t imm = in->imm & 0xFFu;
#define GUARD() s_guard(s, !mmx, mmx)
    switch (op) {
    case 0x10:                                               // MOVUPS MOVUPD MOVSS MOVSD
        GUARD();
        if (mem) { s_load(s, VS, n, false); s_stx(c, VS, g, 16); }
        else     { s_ldx(c, VS, e); s_stx(c, VS, g, n); }
        return true;
    case 0x11:
        GUARD();
        s_ldx(c, VS, g);
        if (mem) s_store(s, VS, n, false); else s_stx(c, VS, e, n);
        return true;
    case 0x12: case 0x16: {                                  // MOVLPx MOVHPx MOVHLPS MOVLHPS
        int hi = op == 0x16;
        if (!mem && p == 1) return false;
        GUARD();
        if (mem) s_load(s, VS, 8, false); else s_ldx(c, VS, e);
        s_ldx(c, VA, g);
        emit(c, a64_enc_vins(3, VA, hi, VS, !mem && !hi));
        s_stx(c, VA, g, 16);
        return true;
    }
    case 0x13: case 0x17:
        if (!mem) return false;
        GUARD();
        s_ldx(c, VS, g);
        if (op == 0x17) emit(c, a64_enc_vdup(1, 3, VS, VS, 1));
        s_store(s, VS, 8, false);
        return true;
    case 0x28:                                               // MOVAPS MOVAPD
        GUARD();
        s_src(s, VS, 16);
        s_stx(c, VS, g, 16);
        return true;
    case 0x29: case 0x2B:
        if (!mem && op == 0x2B) return false;
        GUARD();
        s_ldx(c, VS, g);
        if (mem) s_store(s, VS, 16, true); else s_stx(c, VS, e, 16);
        return true;
    case 0x6E:                                               // MOVD mm/xmm, r/m32
        GUARD();
        if (mem) s_load(s, VS, 4, false); else emit(c, a64_enc_fmov_sw(VS, HOST(e)));
        s_put(s, VS, g);
        return true;
    case 0x7E:
        if (p == 2) {                                        // MOVQ xmm, xmm/m64
            GUARD();
            s_src(s, VS, 8);
            s_mov8(c, VS, VS);
            s_stx(c, VS, g, 16);
            return true;
        }
        GUARD();                                             // MOVD r/m32, mm/xmm
        s_get(s, VS, g);
        if (mem) s_store(s, VS, 4, false); else emit(c, a64_enc_fmov_ws(HOST(e), VS));
        if (mmx) s_mmx_state(s);
        return true;
    case 0x6F:                                               // MOVQ MOVDQA MOVDQU
        GUARD();
        if (mmx) s_src(s, VS, 8);
        else if (mem) s_load(s, VS, 16, p == 1);
        else s_ldx(c, VS, e);
        s_put(s, VS, g);
        return true;
    case 0x7F:
        GUARD();
        s_get(s, VS, g);
        if (!mem) { s_put(s, VS, e); return true; }
        if (mmx) { s_store(s, VS, 8, false); s_mmx_state(s); } else s_store(s, VS, 16, p == 1);
        return true;
    case 0xD6:                                               // MOVQ xmm/m64, xmm
        if (p != 1) return false;
        GUARD();
        s_ldx(c, VS, g);
        if (mem) s_store(s, VS, 8, false); else { s_mov8(c, VS, VS); s_stx(c, VS, e, 16); }
        return true;
    case 0xE7:                                               // MOVNTQ MOVNTDQ
        if (!mem) return false;
        GUARD();
        s_get(s, VS, g);
        s_store(s, VS, mmx ? 8 : 16, !mmx);
        if (mmx) s_mmx_state(s);
        return true;
    case 0x14: case 0x15:                                    // UNPCKxPS/PD
        GUARD();
        s_src(s, VS, 16);
        s_ldx(c, VA, g);
        emit(c, a64_enc_v3(op == 0x14 ? A64_V_ZIP1 : A64_V_ZIP2, 1, dbl ? 3 : 2, VR, VA, VS));
        s_stx(c, VR, g, 16);
        return true;
    case 0xC6:                                               // SHUFPS SHUFPD
        GUARD();
        s_src(s, VS, 16);
        s_ldx(c, VA, g);
        if (dbl) {
            emit(c, a64_enc_vdup(1, 3, VR, VA, (int)(imm & 1)));
            emit(c, a64_enc_vins(3, VR, 1, VS, (int)(imm >> 1 & 1)));
        } else {
            emit(c, a64_enc_vdup(1, 2, VR, VA, (int)(imm & 3)));
            emit(c, a64_enc_vins(2, VR, 1, VA, (int)(imm >> 2 & 3)));
            emit(c, a64_enc_vins(2, VR, 2, VS, (int)(imm >> 4 & 3)));
            emit(c, a64_enc_vins(2, VR, 3, VS, (int)(imm >> 6)));
        }
        s_stx(c, VR, g, 16);
        return true;
    case 0x70:                                               // PSHUFW PSHUFD PSHUFLW PSHUFHW
        GUARD();
        s_src(s, VS, mmx ? 8 : 16);
        if (mmx) s_pick(c, 1, imm, 0, 0);
        else if (p == 1) {
            uint32_t f = imm & 3u;
            if (imm == f * 0x55u) emit(c, a64_enc_vdup(1, 2, VR, VS, (int)f)); else s_pick(c, 2, imm, 0, 0);
        } else {
            emit(c, a64_enc_vmov(VR, VS));
            s_pick(c, 1, imm, p == 2 ? 4 : 0, p == 2 ? 4 : 0);
        }
        s_put(s, VR, g);
        return true;
    case 0x71: case 0x72: case 0x73:                         // shifts by an immediate
        if (mem) return false;
        if (op == 0x73 && !mmx && (g == 3 || g == 7)) {      // PSRLDQ PSLLDQ
            GUARD();
            emit(c, a64_enc_vzero(VR));
            if (imm < 16) {
                s_ldx(c, VS, e);
                if (imm == 0)    emit(c, a64_enc_vmov(VR, VS));
                else if (g == 3) emit(c, a64_enc_vext(VR, VS, VR, (int)imm));
                else             emit(c, a64_enc_vext(VR, VR, VS, 16 - (int)imm));
            }
            s_stx(c, VR, e, 16);
            return true;
        }
        if ((g != 2 && g != 4 && g != 6) || (op == 0x73 && g == 4)) return false;
        GUARD();
        s_get(s, VS, e);
        s_shift_imm(c, op - 0x70, g, (int)imm);
        s_put(s, VR, e);
        return true;
    case 0xC4: {                                             // PINSRW
        GUARD();
        int r = mem ? S_A : HOST(e);
        if (mem) { s_lookup(s, 2, false, false); emit(c, a64_enc_ldr_uxtw(2, S_A, 11, s->ea)); }
        s_get(s, VR, g);
        emit(c, a64_enc_vins_r(1, VR, (int)(imm & (mmx ? 3u : 7u)), r));
        s_put(s, VR, g);
        return true;
    }
    case 0xC5:                                               // PEXTRW
        if (mem) return false;
        GUARD();
        s_get(s, VS, e);
        if (mmx) s_mmx_state(s);
        emit(c, a64_enc_umov(1, HOST(g), VS, (int)(imm & (mmx ? 3u : 7u))));
        return true;
    case 0xD7:                                               // PMOVMSKB
        if (mem) return false;
        GUARD();
        s_get(s, VS, e);
        if (mmx) s_mmx_state(s);
        emit(c, a64_enc_vshr(A64_V_USHR, 1, 0, VR, VS, 7));  // gather the bits, 1 -> 2 -> 4 -> 8
        emit(c, a64_enc_vshr(A64_V_USRA, 1, 1, VR, VR, 7));
        emit(c, a64_enc_vshr(A64_V_USRA, 1, 2, VR, VR, 14));
        emit(c, a64_enc_vshr(A64_V_USRA, 1, 3, VR, VR, 28));
        emit(c, a64_enc_umov(0, HOST(g), VR, 0));
        if (!mmx) {
            emit(c, a64_enc_umov(0, T0, VR, 8));
            emit(c, a64_enc_alu_lsl(A64_OP_ORR, HOST(g), HOST(g), T0, 8));
        }
        return true;
    case 0x50:                                               // MOVMSKPS MOVMSKPD
        if (mem || scalar) return false;
        GUARD();
        s_ldx(c, VS, e);
        emit(c, a64_enc_vshr(A64_V_USHR, 1, dbl ? 3 : 2, VR, VS, dbl ? 63 : 31));
        if (!dbl) emit(c, a64_enc_vshr(A64_V_USRA, 1, 3, VR, VR, 31));
        emit(c, a64_enc_umov(2, T0, VR, 0));
        emit(c, a64_enc_umov(2, T1, VR, 2));
        if (!dbl) { emit(c, a64_enc_ubfx(T0, T0, 0, 2)); emit(c, a64_enc_ubfx(T1, T1, 0, 2)); }
        emit(c, a64_enc_alu_lsl(A64_OP_ORR, HOST(g), T0, T1, dbl ? 1 : 2));
        return true;
    case 0x54: case 0x55: case 0x56: case 0x57: {            // ANDPS ANDNPS ORPS XORPS (and PD)
        static const uint32_t L[4] = { A64_V_AND, A64_V_BIC, A64_V_ORR, A64_V_EOR };
        GUARD();
        if (op == 0x57 && !mem && e == g) { emit(c, a64_enc_vzero(VR)); s_stx(c, VR, g, 16); return true; }
        s_src(s, VS, 16);
        s_ldx(c, VA, g);
        emit(c, op == 0x55 ? a64_enc_v3(A64_V_BIC, 1, 0, VR, VS, VA) : a64_enc_v3(L[op & 3], 1, 0, VR, VA, VS));
        s_stx(c, VR, g, 16);
        return true;
    }
    case 0x51: case 0x58: case 0x59: case 0x5C: case 0x5E: GUARD(); s_arith(s, op, dbl, scalar); return true;
    case 0x5D: case 0x5F: GUARD(); s_minmax(s, op == 0x5F, dbl, scalar); return true;
    case 0xC2: GUARD(); s_cmp(s, (int)(imm & 7u), dbl, scalar); return true;
    case 0x2E: case 0x2F: GUARD(); s_comis(s, dbl); return true;
    case 0x77:                                               // EMMS
        s_guard(s, false, true);
        emit(c, a64_enc_movz(T0, 0xFFFF, 0));
        emit(c, a64_enc_strh(T0, R_CPU, OFF_FPU_TW));
        c->simd &= ~SIMD_MMX;
        return true;
    default: return s_convert(s, op, p);
    }
#undef GUARD
}

// ST_FAIL (and nothing emitted) when the instruction isn't handled here.
static step_t tr_simd(ctx_t *c, const insn_t *in)
{
    uint8_t op = (uint8_t)in->opcode;
    int p = in->rep == 1 ? 2 : in->rep == 2 ? 3 : in->opsz66 ? 1 : 0;
    uint32_t *at = c->e.p;
    int nz = c->nz;
    uint8_t simd = c->simd, vx = c->vx, vm = c->vm;
    if (op == 0xAE || op == 0xC3 || op == 0xF7) return ST_FAIL;
    sctx_t s = { .c = c, .in = in, .sl = &c->j->sl[c->insns], .ea = -1 };
    s.sl->n = 0;
    s.mmx = p == 0 && ((op >= 0x60 && op <= 0x7F) || op == 0xC4 || op == 0xC5 || op >= 0xD1);
    if (in->mod != 3) s.ea = emit_ea(c, in);
    if (s_pint(&s, op, true)) {
        s_guard(&s, !s.mmx, s.mmx);
        s_src(&s, VS, s.mmx ? 8 : 16);
        s_get(&s, VA, in->reg);
        s_pint(&s, op, false);
        s_put(&s, VR, in->reg);
    } else if (!s_other(&s, op, p)) {
        c->e.p = at; c->nz = nz; c->simd = simd; c->vx = vx; c->vm = vm;
        return ST_FAIL;
    }
    bool comis = op == 0x2E || op == 0x2F;
    if (s.sl->n) {
        const jit_hrec_t *rec = new_rec(c, in);
        if (!rec) { c->e.overflow = true; return ST_FAIL; }
        cold_t *k = cold_new(c, COLD_SIMD);
        k->rec = rec;
        k->sl = (int)c->insns;
        k->val = comis;
        k->back = c->e.p;
        c->nz = 0;                                           // the C version is a call
    }
    if (comis) { set_nz(c, K_SUB, NZ_UNSGN); c->cc_known = CC_IN_EFLAGS; }
    return ST_NEXT;
}
