// Minimal AArch64 instruction encoders for the JIT.
// Only the handful of forms the translator needs; each returns the 32-bit word.
// Registers are 0..30 (Wn / Xn), 31 = WZR in the ALU forms used here.
#ifndef A64_H
#define A64_H

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>

typedef struct {
    uint32_t *p;
    uint32_t *end;
    bool      overflow;   // set if the code buffer ran out of room
} emit_t;

static inline void a64_emit(emit_t *e, uint32_t word)
{
    if (e->p < e->end) *e->p++ = word;
    else e->overflow = true;
}

/* ---- encoders ---- */

// MOVZ Wd, #imm16, LSL #(16*hw)
static inline uint32_t a64_enc_movz(int rd, uint16_t imm, int hw)
{ return 0x52800000u | ((uint32_t)hw << 21) | ((uint32_t)imm << 5) | (uint32_t)rd; }

// MOVK Wd, #imm16, LSL #(16*hw)
static inline uint32_t a64_enc_movk(int rd, uint16_t imm, int hw)
{ return 0x72800000u | ((uint32_t)hw << 21) | ((uint32_t)imm << 5) | (uint32_t)rd; }

// LDR Wt, [Xn, #off]   (off: multiple of 4, 0..16380)
static inline uint32_t a64_enc_ldr_w(int rt, int rn, uint32_t off)
{ assert(!(off & 3) && off <= 16380); return 0xB9400000u | ((off >> 2) << 10) | ((uint32_t)rn << 5) | (uint32_t)rt; }

// STR Wt, [Xn, #off]
static inline uint32_t a64_enc_str_w(int rt, int rn, uint32_t off)
{ assert(!(off & 3) && off <= 16380); return 0xB9000000u | ((off >> 2) << 10) | ((uint32_t)rn << 5) | (uint32_t)rt; }

// STRB Wt, [Xn, #off]  (off: 0..4095)
static inline uint32_t a64_enc_strb(int rt, int rn, uint32_t off)
{ assert(off <= 4095); return 0x39000000u | (off << 10) | ((uint32_t)rn << 5) | (uint32_t)rt; }

// Three-register ALU, 32-bit, no shift: Wd = Wn <op> Wm
#define A64_OP_ADD 0x0B000000u
#define A64_OP_SUB 0x4B000000u
#define A64_OP_AND 0x0A000000u
#define A64_OP_ORR 0x2A000000u
#define A64_OP_EOR 0x4A000000u
#define A64_OP_BIC 0x0A200000u
static inline uint32_t a64_enc_alu(uint32_t opbase, int rd, int rn, int rm)
{ return opbase | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd; }

// Same, with the second register shifted left: Wd = Wn <op> (Wm LSL #sh)
static inline uint32_t a64_enc_alu_lsl(uint32_t opbase, int rd, int rn, int rm, int sh)
{ return a64_enc_alu(opbase, rd, rn, rm) | ((uint32_t)sh << 10); }

// MOV Wd, Wm  (ORR Wd, WZR, Wm)
static inline uint32_t a64_enc_mov_w(int rd, int rm)
{ return 0x2A0003E0u | ((uint32_t)rm << 16) | (uint32_t)rd; }

// MVN Wd, Wm  (ORN Wd, WZR, Wm)
static inline uint32_t a64_enc_mvn_w(int rd, int rm)
{ return 0x2A2003E0u | ((uint32_t)rm << 16) | (uint32_t)rd; }

// ADD / SUB Wd, Wn, #imm12
static inline uint32_t a64_enc_add_imm(int rd, int rn, uint32_t imm)
{ assert(imm < 4096); return 0x11000000u | (imm << 10) | ((uint32_t)rn << 5) | (uint32_t)rd; }
static inline uint32_t a64_enc_sub_imm(int rd, int rn, uint32_t imm)
{ assert(imm < 4096); return 0x51000000u | (imm << 10) | ((uint32_t)rn << 5) | (uint32_t)rd; }

// Bitfield moves (32-bit). The usual aliases are built on these.
static inline uint32_t a64_enc_ubfm(int rd, int rn, int immr, int imms)
{ return 0x53000000u | ((uint32_t)immr << 16) | ((uint32_t)imms << 10) | ((uint32_t)rn << 5) | (uint32_t)rd; }
static inline uint32_t a64_enc_sbfm(int rd, int rn, int immr, int imms)
{ return 0x13000000u | ((uint32_t)immr << 16) | ((uint32_t)imms << 10) | ((uint32_t)rn << 5) | (uint32_t)rd; }
static inline uint32_t a64_enc_uxtb(int rd, int rn) { return a64_enc_ubfm(rd, rn, 0, 7); }
static inline uint32_t a64_enc_uxth(int rd, int rn) { return a64_enc_ubfm(rd, rn, 0, 15); }
static inline uint32_t a64_enc_sxtb(int rd, int rn) { return a64_enc_sbfm(rd, rn, 0, 7); }
static inline uint32_t a64_enc_sxth(int rd, int rn) { return a64_enc_sbfm(rd, rn, 0, 15); }
static inline uint32_t a64_enc_lsl_imm(int rd, int rn, int sh) { return a64_enc_ubfm(rd, rn, (32 - sh) & 31, 31 - sh); }
static inline uint32_t a64_enc_lsr_imm(int rd, int rn, int sh) { return a64_enc_ubfm(rd, rn, sh, 31); }
static inline uint32_t a64_enc_asr_imm(int rd, int rn, int sh) { return a64_enc_sbfm(rd, rn, sh, 31); }

// LSLV / LSRV / ASRV Wd, Wn, Wm  (count = Wm mod 32)
static inline uint32_t a64_enc_shiftv_(uint32_t op2, int rd, int rn, int rm)
{ return 0x1AC02000u | (op2 << 10) | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd; }
static inline uint32_t a64_enc_lslv(int rd, int rn, int rm) { return a64_enc_shiftv_(0, rd, rn, rm); }
static inline uint32_t a64_enc_lsrv(int rd, int rn, int rm) { return a64_enc_shiftv_(1, rd, rn, rm); }
static inline uint32_t a64_enc_asrv(int rd, int rn, int rm) { return a64_enc_shiftv_(2, rd, rn, rm); }

// UMULL / SMULL Xd, Wn, Wm  (64-bit product)
static inline uint32_t a64_enc_umull(int rd, int rn, int rm)
{ return 0x9BA07C00u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd; }
static inline uint32_t a64_enc_smull(int rd, int rn, int rm)
{ return 0x9B207C00u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd; }
// LSR Xd, Xn, #sh  (UBFM, 64-bit)
static inline uint32_t a64_enc_lsr_x_imm(int rd, int rn, int sh)
{ return 0xD340FC00u | ((uint32_t)sh << 16) | ((uint32_t)rn << 5) | (uint32_t)rd; }
// 64-bit forms for the x87 code: LSL Xd, Xn, #sh; UBFX Xd, Xn, #lsb, #width; ORR Xd, Xn, Xm;
// CMP Xn, Xm; CBZ / CBNZ Xt.
static inline uint32_t a64_enc_lsl_x_imm(int rd, int rn, int sh)
{ return 0xD3400000u | ((uint32_t)((64 - sh) & 63) << 16) | ((uint32_t)(63 - sh) << 10) | ((uint32_t)rn << 5) | (uint32_t)rd; }
static inline uint32_t a64_enc_ubfx_x(int rd, int rn, int lsb, int width)
{ return 0xD3400000u | ((uint32_t)lsb << 16) | ((uint32_t)(lsb + width - 1) << 10) | ((uint32_t)rn << 5) | (uint32_t)rd; }
static inline uint32_t a64_enc_orr_x(int rd, int rn, int rm)
{ return 0xAA000000u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd; }
static inline uint32_t a64_enc_cmp_x(int rn, int rm)
{ return 0xEB00001Fu | ((uint32_t)rm << 16) | ((uint32_t)rn << 5); }
static inline uint32_t a64_enc_cbz_x(int rt, int32_t words)
{ return 0xB4000000u | (((uint32_t)words & 0x7FFFFu) << 5) | (uint32_t)rt; }
static inline uint32_t a64_enc_cbnz_x(int rt, int32_t words)
{ return 0xB5000000u | (((uint32_t)words & 0x7FFFFu) << 5) | (uint32_t)rt; }

// CMP Xn, Wm, SXTW  (does the 64-bit value equal its sign-extended low half?)
static inline uint32_t a64_enc_cmp_x_sxtw(int rn, int rm)
{ return 0xEB20C01Fu | ((uint32_t)rm << 16) | ((uint32_t)rn << 5); }

// LDRH / STRH Wt, [Xn, #off]  (off: multiple of 2, 0..8190)
static inline uint32_t a64_enc_ldrh(int rt, int rn, uint32_t off)
{ assert(!(off & 1) && off <= 8190); return 0x79400000u | ((off >> 1) << 10) | ((uint32_t)rn << 5) | (uint32_t)rt; }
static inline uint32_t a64_enc_strh(int rt, int rn, uint32_t off)
{ assert(!(off & 1) && off <= 8190); return 0x79000000u | ((off >> 1) << 10) | ((uint32_t)rn << 5) | (uint32_t)rt; }

// LDRB Wt, [Xn, #off]  (off: 0..4095)
static inline uint32_t a64_enc_ldrb(int rt, int rn, uint32_t off)
{ assert(off <= 4095); return 0x39400000u | (off << 10) | ((uint32_t)rn << 5) | (uint32_t)rt; }

/* 64-bit forms used for the block prologue/epilogue and helper calls. */

// MOVZ / MOVK Xd, #imm16, LSL #(16*hw)
static inline uint32_t a64_enc_movz_x(int rd, uint16_t imm, int hw)
{ return 0xD2800000u | ((uint32_t)hw << 21) | ((uint32_t)imm << 5) | (uint32_t)rd; }
static inline uint32_t a64_enc_movk_x(int rd, uint16_t imm, int hw)
{ return 0xF2800000u | ((uint32_t)hw << 21) | ((uint32_t)imm << 5) | (uint32_t)rd; }

// MOV Xd, Xm  (ORR Xd, XZR, Xm)
static inline uint32_t a64_enc_mov_x(int rd, int rm)
{ return 0xAA0003E0u | ((uint32_t)rm << 16) | (uint32_t)rd; }

// STP / LDP Xt1, Xt2: pre-index store, post-index load, signed-offset forms.
// off: multiple of 8, -512..504.
static inline uint32_t a64_pair_(uint32_t base, int t1, int t2, int rn, int off)
{ assert(!(off & 7) && off >= -512 && off <= 504);
  return base | (((uint32_t)(off / 8) & 0x7Fu) << 15) | ((uint32_t)t2 << 10) | ((uint32_t)rn << 5) | (uint32_t)t1; }
static inline uint32_t a64_enc_stp_pre (int t1, int t2, int rn, int off) { return a64_pair_(0xA9800000u, t1, t2, rn, off); }
static inline uint32_t a64_enc_ldp_post(int t1, int t2, int rn, int off) { return a64_pair_(0xA8C00000u, t1, t2, rn, off); }
static inline uint32_t a64_enc_stp_off (int t1, int t2, int rn, int off) { return a64_pair_(0xA9000000u, t1, t2, rn, off); }
static inline uint32_t a64_enc_ldp_off (int t1, int t2, int rn, int off) { return a64_pair_(0xA9400000u, t1, t2, rn, off); }

// STP / LDP Wt1, Wt2, [Xn, #off]  (off: multiple of 4, -256..252)
static inline uint32_t a64_pair_w_(uint32_t base, int t1, int t2, int rn, uint32_t off)
{ assert(!(off & 3) && off <= 252);
  return base | ((off / 4) << 15) | ((uint32_t)t2 << 10) | ((uint32_t)rn << 5) | (uint32_t)t1; }
static inline uint32_t a64_enc_stp_w(int t1, int t2, int rn, uint32_t off) { return a64_pair_w_(0x29000000u, t1, t2, rn, off); }
static inline uint32_t a64_enc_ldp_w(int t1, int t2, int rn, uint32_t off) { return a64_pair_w_(0x29400000u, t1, t2, rn, off); }

// STR / LDR Xt, [Xn, #off]  (off: multiple of 8, 0..32760)
static inline uint32_t a64_enc_str_x(int rt, int rn, uint32_t off)
{ assert(!(off & 7) && off <= 32760); return 0xF9000000u | ((off >> 3) << 10) | ((uint32_t)rn << 5) | (uint32_t)rt; }
static inline uint32_t a64_enc_ldr_x(int rt, int rn, uint32_t off)
{ assert(!(off & 7) && off <= 32760); return 0xF9400000u | ((off >> 3) << 10) | ((uint32_t)rn << 5) | (uint32_t)rt; }

// Branches. Offsets are in instructions (words), relative to the branch itself.
static inline uint32_t a64_enc_b(int32_t words)
{ return 0x14000000u | ((uint32_t)words & 0x3FFFFFFu); }
static inline uint32_t a64_enc_bcond(int cond, int32_t words)
{ return 0x54000000u | (((uint32_t)words & 0x7FFFFu) << 5) | (uint32_t)cond; }
static inline uint32_t a64_enc_cbz_w(int rt, int32_t words)
{ return 0x34000000u | (((uint32_t)words & 0x7FFFFu) << 5) | (uint32_t)rt; }
static inline uint32_t a64_enc_cbnz_w(int rt, int32_t words)
{ return 0x35000000u | (((uint32_t)words & 0x7FFFFu) << 5) | (uint32_t)rt; }

// Condition codes for B.cond / CSEL
enum { A64_EQ = 0, A64_NE = 1, A64_HS = 2, A64_LO = 3, A64_MI = 4, A64_PL = 5, A64_VS = 6, A64_VC = 7,
       A64_HI = 8, A64_LS = 9, A64_GE = 10, A64_LT = 11, A64_GT = 12, A64_LE = 13 };

// SUBS Wd, Wn, #imm12
static inline uint32_t a64_enc_subs_imm(int rd, int rn, uint32_t imm)
{ assert(imm < 4096); return 0x71000000u | (imm << 10) | ((uint32_t)rn << 5) | (uint32_t)rd; }

// ADR Xd, #bytes  (PC-relative, +-1 MB)
static inline uint32_t a64_enc_adr(int rd, int32_t bytes)
{ return 0x10000000u | (((uint32_t)bytes & 3u) << 29) | ((((uint32_t)bytes >> 2) & 0x7FFFFu) << 5) | (uint32_t)rd; }

// CMN Wn, Wm (ADDS WZR, Wn, Wm) and TST Wn, Wm (ANDS WZR, Wn, Wm)
static inline uint32_t a64_enc_cmn_w(int rn, int rm)
{ return 0x2B00001Fu | ((uint32_t)rm << 16) | ((uint32_t)rn << 5); }
static inline uint32_t a64_enc_tst_w(int rn, int rm)
{ return 0x6A00001Fu | ((uint32_t)rm << 16) | ((uint32_t)rn << 5); }

// CSET Wd, cond  (CSINC Wd, WZR, WZR, !cond)
static inline uint32_t a64_enc_cset(int rd, int cond)
{ return 0x1A9F07E0u | ((uint32_t)(cond ^ 1) << 12) | (uint32_t)rd; }

// Wd = Wn <op> (Wm LSR #sh)
static inline uint32_t a64_enc_alu_lsr(uint32_t opbase, int rd, int rn, int rm, int sh)
{ return a64_enc_alu(opbase, rd, rn, rm) | (1u << 22) | ((uint32_t)sh << 10); }

// BR Xn
static inline uint32_t a64_enc_br(int rn) { return 0xD61F0000u | ((uint32_t)rn << 5); }

// UBFX Wd, Wn, #lsb, #width
static inline uint32_t a64_enc_ubfx(int rd, int rn, int lsb, int width)
{ return a64_enc_ubfm(rd, rn, lsb, lsb + width - 1); }

// ADD Xd, Xn, Xm, LSL #sh
static inline uint32_t a64_enc_add_x_lsl(int rd, int rn, int rm, int sh)
{ return 0x8B000000u | ((uint32_t)rm << 16) | ((uint32_t)sh << 10) | ((uint32_t)rn << 5) | (uint32_t)rd; }

// CMP Wn, Wm  (SUBS WZR, Wn, Wm)
static inline uint32_t a64_enc_cmp_w(int rn, int rm)
{ return 0x6B00001Fu | ((uint32_t)rm << 16) | ((uint32_t)rn << 5); }

// LDR{B,H,} / STR{B,H,} Wt, [Xn, Wm, UXTW]   (size 1, 2 or 4 bytes)
static inline uint32_t a64_size_bits_(int size) { return size == 8 ? 0xC0000000u : size == 4 ? 0x80000000u : size == 2 ? 0x40000000u : 0; }
static inline uint32_t a64_enc_ldr_uxtw(int size, int rt, int rn, int rm)
{ return 0x38604800u | a64_size_bits_(size) | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rt; }
static inline uint32_t a64_enc_str_uxtw(int size, int rt, int rn, int rm)
{ return 0x38204800u | a64_size_bits_(size) | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rt; }

// CMP Wn, #imm12  (SUBS WZR, Wn, #imm)
static inline uint32_t a64_enc_cmp_imm(int rn, uint32_t imm)
{ assert(imm < 4096); return 0x7100001Fu | (imm << 10) | ((uint32_t)rn << 5); }

// CSEL Wd, Wn, Wm, cond   (Wd = cond ? Wn : Wm)
static inline uint32_t a64_enc_csel(int rd, int rn, int rm, int cond)
{ return 0x1A800000u | ((uint32_t)rm << 16) | ((uint32_t)cond << 12) | ((uint32_t)rn << 5) | (uint32_t)rd; }

// BFI Wd, Wn, #lsb, #width  (BFM Wd, Wn, #(-lsb mod 32), #(width - 1))
static inline uint32_t a64_enc_bfi(int rd, int rn, int lsb, int width)
{ return 0x33000000u | ((uint32_t)((32 - lsb) & 31) << 16) | ((uint32_t)(width - 1) << 10) | ((uint32_t)rn << 5) | (uint32_t)rd; }

// BL #words (+-128 MB)
static inline uint32_t a64_enc_bl(int32_t words) { return 0x94000000u | ((uint32_t)words & 0x3FFFFFFu); }

// BLR Xn
static inline uint32_t a64_enc_blr(int rn) { return 0xD63F0000u | ((uint32_t)rn << 5); }

// 64-bit forms for the x87 arithmetic. A64_X turns the three-register ALU forms above (also
// with a shift) and LSLV/LSRV/CSEL into their X-register versions.
#define A64_X 0x80000000u
#define A64_OP_ADDS 0x2B000000u
#define A64_OP_SUBS 0x6B000000u
#define A64_OP_SBC  0x5A000000u      // Rd = Rn - Rm - !C  (no shift allowed)
// CLZ Xd, Xn
static inline uint32_t a64_enc_clz_x(int rd, int rn) { return 0xDAC01000u | ((uint32_t)rn << 5) | (uint32_t)rd; }
// MUL Xd, Xn, Xm (low 64 bits) and UMULH Xd, Xn, Xm (high 64 bits of the unsigned product)
static inline uint32_t a64_enc_mul_x(int rd, int rn, int rm)
{ return 0x9B007C00u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd; }
static inline uint32_t a64_enc_umulh(int rd, int rn, int rm)
{ return 0x9BC07C00u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd; }
// CMP Xn, #imm12
static inline uint32_t a64_enc_cmp_x_imm(int rn, uint32_t imm)
{ assert(imm < 4096); return 0xF100001Fu | (imm << 10) | ((uint32_t)rn << 5); }

// UDIV / SDIV (| A64_X for 64 bits); MSUB Xd = Xa - Xn * Xm; EXTR Wd = low word of (Wn:Wm >> lsb),
// RORV, REV; SXTW Xd, Wn
static inline uint32_t a64_enc_udiv(int rd, int rn, int rm) { return 0x1AC00800u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd; }
static inline uint32_t a64_enc_sdiv(int rd, int rn, int rm) { return 0x1AC00C00u | ((uint32_t)rm << 16) | ((uint32_t)rn << 5) | (uint32_t)rd; }
static inline uint32_t a64_enc_msub_x(int rd, int rn, int rm, int ra)
{ return 0x9B008000u | ((uint32_t)rm << 16) | ((uint32_t)ra << 10) | ((uint32_t)rn << 5) | (uint32_t)rd; }
static inline uint32_t a64_enc_extr(int rd, int rn, int rm, int lsb)
{ return 0x13800000u | ((uint32_t)rm << 16) | ((uint32_t)lsb << 10) | ((uint32_t)rn << 5) | (uint32_t)rd; }
static inline uint32_t a64_enc_rorv(int rd, int rn, int rm) { return a64_enc_shiftv_(3, rd, rn, rm); }
static inline uint32_t a64_enc_rev(int rd, int rn) { return 0x5AC00800u | ((uint32_t)rn << 5) | (uint32_t)rd; }
static inline uint32_t a64_enc_sxtw(int rd, int rn) { return 0x93407C00u | ((uint32_t)rn << 5) | (uint32_t)rd; }

#define A64_RET 0xD65F03C0u
#define A64_SP  31     // as a base register in loads/stores
#define A64_ZR  31     // as a data register in ALU forms and STR

/* ---- emit helpers ---- */

// Load an arbitrary 32-bit constant into Wd.
static inline void a64_mov_imm32(emit_t *e, int rd, uint32_t v)
{
    uint16_t lo = (uint16_t)v, hi = (uint16_t)(v >> 16);
    if (hi == 0)       a64_emit(e, a64_enc_movz(rd, lo, 0));
    else if (lo == 0)  a64_emit(e, a64_enc_movz(rd, hi, 1));
    else if (hi == 0xFFFF) a64_emit(e, 0x12800000u | ((uint32_t)(uint16_t)~lo << 5) | (uint32_t)rd);   // MOVN
    else {
        a64_emit(e, a64_enc_movz(rd, lo, 0));
        a64_emit(e, a64_enc_movk(rd, hi, 1));
    }
}

// Load an arbitrary 64-bit constant (e.g. a helper address) into Xd.
static inline void a64_mov_imm64(emit_t *e, int rd, uint64_t v)
{
    a64_emit(e, a64_enc_movz_x(rd, (uint16_t)v, 0));
    for (int hw = 1; hw < 4; hw++) {
        uint16_t part = (uint16_t)(v >> (16 * hw));
        if (part) a64_emit(e, a64_enc_movk_x(rd, part, hw));
    }
}

/* ---- SIMD and floating point (V registers) ----
 * q: all 128 bits (else the low 64, the rest becomes zero). size: 0 bytes, 1 halfwords, 2 words,
 * 3 doublewords. */
// Three registers of the same shape.
#define A64_V_ADD    0x0E208400u
#define A64_V_SUB    0x2E208400u
#define A64_V_MUL    0x0E209C00u
#define A64_V_ADDP   0x0E20BC00u
#define A64_V_SQADD  0x0E200C00u
#define A64_V_UQADD  0x2E200C00u
#define A64_V_SQSUB  0x0E202C00u
#define A64_V_UQSUB  0x2E202C00u
#define A64_V_URHADD 0x2E201400u
#define A64_V_CMGT   0x0E203400u
#define A64_V_CMHI   0x2E203400u
#define A64_V_CMEQ   0x2E208C00u
#define A64_V_SSHL   0x0E204400u
#define A64_V_USHL   0x2E204400u
#define A64_V_SMAX   0x0E206400u
#define A64_V_SMIN   0x0E206C00u
#define A64_V_UMAX   0x2E206400u
#define A64_V_UMIN   0x2E206C00u
#define A64_V_UABD   0x2E207400u
#define A64_V_ZIP1   0x0E003800u
#define A64_V_ZIP2   0x0E007800u
#define A64_V_UZP2   0x0E005800u
#define A64_V_SMULL  0x0E20C000u      // widening: q = take the high halves ("2" form)
#define A64_V_UMULL  0x2E20C000u
// The same, without a size (pass 0)
#define A64_V_AND    0x0E201C00u
#define A64_V_BIC    0x0E601C00u
#define A64_V_ORR    0x0EA01C00u
#define A64_V_EOR    0x2E201C00u
#define A64_V_BSL    0x2E601C00u      // Vd = Vd ? Vn : Vm
// Floating point: size 0 single, 1 double
#define A64_V_FADD   0x0E20D400u
#define A64_V_FSUB   0x0EA0D400u
#define A64_V_FMUL   0x2E20DC00u
#define A64_V_FDIV   0x2E20FC00u
#define A64_V_FCMEQ  0x0E20E400u
#define A64_V_FCMGE  0x2E20E400u
#define A64_V_FCMGT  0x2EA0E400u
#define A64_V_FACGT  0x2EA0EC00u
static inline uint32_t a64_enc_v3(uint32_t base, int q, int size, int rd, int rn, int rm)
{ return base | (uint32_t)q << 30 | (uint32_t)size << 22 | (uint32_t)rm << 16 | (uint32_t)rn << 5 | (uint32_t)rd; }

// Two registers. The narrowing ones take the size of the result; q = write the high half ("2" form).
#define A64_V_XTN    0x0E212800u
#define A64_V_SQXTN  0x0E214800u
#define A64_V_SQXTUN 0x2E212800u
#define A64_V_UADDLP 0x2E202800u
#define A64_V_CMEQ0  0x0E209800u
#define A64_V_NOT    0x2E205800u      // size 0
#define A64_V_UMINV  0x2E31A800u      // the smallest lane
#define A64_V_FCVTL  0x0E217800u      // size 1: two singles -> doubles
#define A64_V_FCVTN  0x0E216800u      // size 1: doubles -> two singles
#define A64_V_SCVTF  0x0E21D800u      // size 0 single, 1 double
#define A64_V_FCVTNS 0x0E21A800u
#define A64_V_FCVTZS 0x0EA1B800u
#define A64_V_FSQRT  0x2EA1F800u
static inline uint32_t a64_enc_v2(uint32_t base, int q, int size, int rd, int rn)
{ return base | (uint32_t)q << 30 | (uint32_t)size << 22 | (uint32_t)rn << 5 | (uint32_t)rd; }

// Shifts by an immediate: right 1..lane bits, left 0..lane bits - 1.
#define A64_V_SSHR   0x0F000400u
#define A64_V_USHR   0x2F000400u
#define A64_V_USRA   0x2F001400u      // shift right and add
#define A64_V_SHL    0x0F005400u
#define A64_V_SSHLL  0x0F00A400u      // widening left shift (n = 0: sign extension)
static inline uint32_t a64_enc_vshr(uint32_t base, int q, int size, int rd, int rn, int n)
{ return base | (uint32_t)q << 30 | (uint32_t)((16 << size) - n) << 16 | (uint32_t)rn << 5 | (uint32_t)rd; }
static inline uint32_t a64_enc_vshl(uint32_t base, int q, int size, int rd, int rn, int n)
{ return base | (uint32_t)q << 30 | (uint32_t)((8 << size) + n) << 16 | (uint32_t)rn << 5 | (uint32_t)rd; }

// Lanes: DUP Vd, Vn[i] / DUP Vd, Rn / INS Vd[i], Vn[k] / INS Vd[i], Rn / UMOV Wd|Xd, Vn[i]; EXT
static inline uint32_t a64_lane_(int size, int i) { return (uint32_t)((i << 1 | 1) << size) << 16; }
static inline uint32_t a64_enc_vdup(int q, int size, int rd, int rn, int i)
{ return 0x0E000400u | (uint32_t)q << 30 | a64_lane_(size, i) | (uint32_t)rn << 5 | (uint32_t)rd; }
static inline uint32_t a64_enc_vdup_r(int q, int size, int rd, int rn)
{ return 0x0E000C00u | (uint32_t)q << 30 | a64_lane_(size, 0) | (uint32_t)rn << 5 | (uint32_t)rd; }
static inline uint32_t a64_enc_vins(int size, int rd, int i, int rn, int k)
{ return 0x6E000400u | a64_lane_(size, i) | (uint32_t)(k << size) << 11 | (uint32_t)rn << 5 | (uint32_t)rd; }
static inline uint32_t a64_enc_vins_r(int size, int rd, int i, int rn)
{ return 0x4E001C00u | a64_lane_(size, i) | (uint32_t)rn << 5 | (uint32_t)rd; }
static inline uint32_t a64_enc_umov(int size, int rd, int rn, int i)
{ return 0x0E003C00u | (size == 3 ? 1u << 30 : 0) | a64_lane_(size, i) | (uint32_t)rn << 5 | (uint32_t)rd; }
static inline uint32_t a64_enc_vext(int rd, int rn, int rm, int bytes)
{ return 0x6E000000u | (uint32_t)rm << 16 | (uint32_t)bytes << 11 | (uint32_t)rn << 5 | (uint32_t)rd; }
static inline uint32_t a64_enc_vmov(int rd, int rn) { return a64_enc_v3(A64_V_ORR, 1, 0, rd, rn, rn); }
static inline uint32_t a64_enc_vzero(int rd) { return 0x6F00E400u | (uint32_t)rd; }
static inline uint32_t a64_enc_vones(int rd) { return 0x6F07E7E0u | (uint32_t)rd; }
// MOVI Vd.4S, #imm8, LSL #24
static inline uint32_t a64_enc_vmovi_top(int rd, uint32_t b)
{ return 0x4F006400u | (b >> 5) << 16 | (b & 31u) << 5 | (uint32_t)rd; }

// Scalars; dbl: double (else single)
#define A64_F_ADD   0x1E202800u
#define A64_F_SUB   0x1E203800u
#define A64_F_MUL   0x1E200800u
#define A64_F_DIV   0x1E201800u
#define A64_F_SQRT  0x1E21C000u       // rm = 0
#define A64_F_TO_D  0x1E22C000u       // FCVT Dd, Sn (dbl = 0)
#define A64_F_TO_S  0x1E624000u       // FCVT Sd, Dn (dbl = 0)
#define A64_F_SCVTF 0x1E220000u       // Sd/Dd from Wn
#define A64_F_CVTZS 0x1E380000u       // Wd from Sn/Dn, toward zero
#define A64_F_CVTNS 0x1E200000u       // Wd from Sn/Dn, to nearest
static inline uint32_t a64_enc_f(uint32_t base, int dbl, int rd, int rn, int rm)
{ return base | (uint32_t)dbl << 22 | (uint32_t)rm << 16 | (uint32_t)rn << 5 | (uint32_t)rd; }
static inline uint32_t a64_enc_fcmp(int dbl, int rn, int rm) { return a64_enc_f(0x1E202000u, dbl, 0, rn, rm); }
static inline uint32_t a64_enc_fmov_ws(int rd, int vn) { return 0x1E260000u | (uint32_t)vn << 5 | (uint32_t)rd; }
static inline uint32_t a64_enc_fmov_sw(int vd, int rn) { return 0x1E270000u | (uint32_t)rn << 5 | (uint32_t)vd; }
static inline uint32_t a64_enc_fmov_xd(int rd, int vn) { return 0x9E660000u | (uint32_t)vn << 5 | (uint32_t)rd; }
static inline uint32_t a64_enc_fmov_dx(int vd, int rn) { return 0x9E670000u | (uint32_t)rn << 5 | (uint32_t)vd; }

// Loads and stores of 4, 8 or 16 bytes (the rest of the register becomes zero): [Xn, #off] with off a
// multiple of the size, [Xn, Wm, UXTW].
static inline uint32_t a64_vsize_(int n) { return n == 16 ? 0x00800000u : n == 8 ? 0xC0000000u : 0x80000000u; }
static inline uint32_t a64_enc_vldst(bool store, int n, int vt, int rn, uint32_t off)
{ assert(off % (uint32_t)n == 0 && off / (uint32_t)n < 4096);
  return (store ? 0x3D000000u : 0x3D400000u) | a64_vsize_(n) | (off / (uint32_t)n) << 10 | (uint32_t)rn << 5 | (uint32_t)vt; }
static inline uint32_t a64_enc_vldst_uxtw(bool store, int n, int vt, int rn, int rm)
{ return (store ? 0x3C204800u : 0x3C604800u) | a64_vsize_(n) | (uint32_t)rm << 16 | (uint32_t)rn << 5 | (uint32_t)vt; }

static inline uint32_t a64_enc_add_x_imm(int rd, int rn, uint32_t imm)
{ assert(imm < 4096); return 0x91000000u | imm << 10 | (uint32_t)rn << 5 | (uint32_t)rd; }
// ORR Wd, Wn, Wm, LSL #sh is a64_enc_alu_lsl. MSR NZCV, Xt:
// MRS Xt, FPSR
static inline uint32_t a64_enc_mrs_fpsr(int rt) { return 0xD53B4420u | (uint32_t)rt; }
static inline uint32_t a64_enc_msr_nzcv(int rt) { return 0xD51B4200u | (uint32_t)rt; }

#endif
