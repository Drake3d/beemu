#include "jit.h"
#include "a64.h"
#include "decode.h"
#include "flags.h"
#include "fpu.h"
#include "helpers.h"
#include "simd.h"
#include "system.h"
#include <assert.h>
#include <setjmp.h>
#include <stdio.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__)
#define JIT_HOST_ARM64 1
#include <sys/mman.h>
#if defined(__APPLE__)
#include <libkern/OSCacheControl.h>
#include <pthread.h>
#endif
#endif

#define MAX_BLOCK_INSNS  64
#define TABLE_BITS       14
#define TABLE_SIZE       (1u << TABLE_BITS)
#define MAX_ENTRIES      32768    // blocks between full flushes
#define MIN_FREE_WORDS   32768    // headroom required before translating a block

/* Guest-state offsets baked into generated code. All must fit the
 * scaled-immediate forms of LDR/STR/LDRH/STRH/LDRB/STRB. */
#define OFF_GPR(r)      ((uint32_t)(offsetof(cpu_t, gpr) + 4u * (unsigned)(r)))
#define OFF_EIP         ((uint32_t)offsetof(cpu_t, eip))
#define OFF_EFLAGS      ((uint32_t)offsetof(cpu_t, eflags))
#define OFF_CC_OP       ((uint32_t)offsetof(cpu_t, cc_op))
#define OFF_CC_DST      ((uint32_t)offsetof(cpu_t, cc_dst))
#define OFF_CC_SRC1     ((uint32_t)offsetof(cpu_t, cc_src1))
#define OFF_CC_SRC2     ((uint32_t)offsetof(cpu_t, cc_src2))
#define OFF_HALTED      ((uint32_t)offsetof(cpu_t, halted))
#define OFF_SMC         ((uint32_t)offsetof(cpu_t, smc_hit))
#define OFF_FTLB_BASE   ((uint32_t)offsetof(cpu_t, ftlb_base))
#define OFF_JC_BASE     ((uint32_t)offsetof(cpu_t, jc_base))
#define OFF_CHAIN_FROM  ((uint32_t)offsetof(cpu_t, chain_from))
#define OFF_CHAIN_BUDGET ((uint32_t)offsetof(cpu_t, chain_budget))
#define OFF_INTR_LINE   ((uint32_t)offsetof(cpu_t, intr_line))
#define OFF_SEG_SEL(s)  ((uint32_t)(offsetof(cpu_t, seg) + sizeof(seg_t) * (unsigned)(s) + offsetof(seg_t, selector)))
#define OFF_SEG_BASE(s) ((uint32_t)(offsetof(cpu_t, seg) + sizeof(seg_t) * (unsigned)(s) + offsetof(seg_t, base)))
#define OFF_CR0         ((uint32_t)offsetof(cpu_t, cr0))
#define OFF_ST          ((uint32_t)offsetof(cpu_t, st))
#define OFF_FPU_CW      ((uint32_t)offsetof(cpu_t, fpu_cw))
#define OFF_FPU_SW      ((uint32_t)offsetof(cpu_t, fpu_sw))
#define OFF_FPU_TW      ((uint32_t)offsetof(cpu_t, fpu_tw))
#define OFF_FPU_IP      ((uint32_t)offsetof(cpu_t, fpu_ip))
#define OFF_FPU_DP      ((uint32_t)offsetof(cpu_t, fpu_dp))
#define OFF_FPU_CS      ((uint32_t)offsetof(cpu_t, fpu_cs))
#define OFF_FPU_DS      ((uint32_t)offsetof(cpu_t, fpu_ds))
#define OFF_FPU_OP      ((uint32_t)offsetof(cpu_t, fpu_op))

_Static_assert(sizeof(ftlb_entry_t) == 32 && offsetof(ftlb_entry_t, addend) == 16, "fast TLB layout");
_Static_assert(offsetof(cpu_t, ftlb_base) % 8 == 0 && offsetof(cpu_t, ftlb_base) <= 32760, "ftlb_base offset");
_Static_assert(sizeof(jc_entry_t) == 16 && offsetof(jc_entry_t, body) == 8, "jump cache layout");
_Static_assert(offsetof(cpu_t, jc_base) % 8 == 0 && offsetof(cpu_t, jc_base) <= 32760, "jc_base offset");
_Static_assert(offsetof(cpu_t, chain_from) % 8 == 0 && offsetof(cpu_t, chain_from) <= 32760, "chain_from offset");
_Static_assert(offsetof(cpu_t, chain_budget) % 4 == 0, "chain_budget alignment");
_Static_assert(sizeof(((cpu_t *)0)->intr_line) == 1 && offsetof(cpu_t, intr_line) < 4096, "intr_line for LDRB");
_Static_assert(sizeof(cc_op_t) == 4, "cc_op_t must be 32-bit for STR W");
_Static_assert(sizeof(((cpu_t *)0)->halted) == 1, "halted must be one byte for STRB");
_Static_assert(offsetof(cpu_t, halted) < 4096, "halted offset must fit STRB immediate");
_Static_assert(offsetof(cpu_t, gpr) + 32 <= 252, "gpr offsets must fit STP immediates");
_Static_assert(offsetof(cpu_t, cc_dst) == offsetof(cpu_t, cc_op) + 4 && offsetof(cpu_t, cc_src2) == offsetof(cpu_t, cc_src1) + 4 &&
               offsetof(cpu_t, cc_src1) <= 252, "cc fields are stored in pairs");
_Static_assert(offsetof(cpu_t, seg) + 6 * sizeof(seg_t) < 4096, "seg offsets must fit LDRH immediates");
_Static_assert(offsetof(cpu_t, cc_src2) < 16380, "cpu_t fields must fit LDR/STR immediates");

// One translated block. Valid entries are linked into a hash bucket (by physical
// address) and into the list of each physical page they were decoded from, so a
// write to code invalidates just that page's blocks.
typedef struct {
    uint32_t phys, mode;
    uint32_t eip, cs_base;    // where it was translated: blocks embed absolute eips (call return
                              // addresses, branch targets), so a page mapped at two linear
                              // addresses (BeOS shares add-on text between teams) needs two blocks
    uint32_t next;            // next entry in the hash bucket (index + 1, 0 = end)
    uint32_t page[2];         // physical page numbers the block was decoded from
    uint32_t page_next[2];    // next entry in each page's list (index + 1)
    uint8_t  n_pages;
    bool     valid;
    jit_block_info info;
} entry_t;

// Helper records (copies of decoded instructions) referenced by generated code.
// Chunks are never freed before jit_destroy: a flush can happen in the middle of
// a running block (self-modifying code), so records are only reused by later
// translations, which run from the dispatcher.
#define ARENA_CHUNK 512
typedef struct arena_chunk {
    struct arena_chunk *next;
    uint32_t used;
    jit_hrec_t recs[ARENA_CHUNK];
} arena_chunk_t;

struct jit {
    uint32_t   trace[JIT_TRACE_LEN];
    uint32_t   trace_pos;
    bool       single_step;
    uint32_t   trace_lo, trace_hi;
    mem_bus_t *bus;
    arena_chunk_t *arena_head, *arena_cur;
    uint32_t *buf;
    size_t    buf_words;
    uint32_t *top;
    // Code shared by all blocks, at the start of buf (emit_stubs):
    uint32_t *stub_enter;     // C calls this to run a block
    uint32_t *stub_exit_eip;  // leave with exit code w0 and eip w9
    uint32_t *exit_stub;      // leave with exit code w0
    uint32_t *stub_read, *stub_write, *stub_helper, *stub_call, *stub_call_gpr, *stub_cf, *stub_flags;
    uint32_t  stub_words;
    struct slowlist *sl;      // per instruction of the block being translated: branches to its x87 slow path
    uint32_t *x87_core[3];    // shared x87 add / mul / sub routines (after the exit stub)
    int       write_depth;    // nested write_begin() calls
    uint32_t *bucket;         // TABLE_SIZE heads (entry index + 1)
    entry_t  *pool;           // MAX_ENTRIES
    uint32_t  n_entries;
    uint32_t *page_head;      // per physical page: first entry (index + 1)
    uint64_t *code_bits;      // per physical page: 64-byte chunks holding translated code
    uint64_t  translated;
    uint64_t  inval_pages, inval_blocks, flush_full, flush_other;   // BEEMU_STATS counters
    bool      fastmem;        // inline fast-TLB memory path (BEEMU_NO_FASTMEM=1 turns it off)
    bool      chaining;       // block chaining (BEEMU_NO_CHAIN=1 turns it off)
    bool      inline_flags;   // inline condition / carry evaluation (BEEMU_NO_INLINE_FLAGS=1 turns it off)
    bool      jump_cache;     // inline jump-cache lookup at dynamic exits (BEEMU_NO_JUMP_CACHE=1 turns it off)
    bool      x87_direct;     // common x87 forms call fpu_jit_* directly (BEEMU_NO_X87_JIT=1 turns it off)
    bool      x87_inline;      // x87 data moves as ARM64 code (BEEMU_NO_X87_INLINE)
    bool      flag_opt;       // skip flags nobody can see, fuse compare and branch (BEEMU_NO_FLAG_OPT=1)
    bool      superblocks;    // blocks go on past a conditional branch (BEEMU_NO_SUPERBLOCKS=1)
    bool      inline_simd;    // tr_simd (BEEMU_NO_INLINE_SIMD=1)
    bool      inline_more;    // tr_inline (BEEMU_NO_INLINE_MORE=1)
    bool      inline_alu;      // shifts and 32-bit multiplies as ARM64 code (BEEMU_NO_INLINE_ALU)
    bool      pause_yields;   // PAUSE ends the block (several CPUs share the thread): jit_set_smp()
    uint64_t  flush_gen;      // bumped by every full flush (old exit slots are gone)
    uint64_t  links;          // BEEMU_STATS: chain slots patched
    bool      stats;          // BEEMU_STATS=1
    uint64_t  dispatches;
    struct { uint32_t lin; uint32_t n; } hot[4096];   // dispatcher entries by guest address (stats only)
    cpu_t    *cpus[8];        // CPUs that ran here (their fast TLBs follow code pages / map changes)
    int       n_cpus;
    bool      executable;
};

/* ------------------------------------------------------------------ */
/* Code buffer                                                         */
/* ------------------------------------------------------------------ */

static uint32_t *alloc_code(size_t bytes, bool *executable)
{
#if JIT_HOST_ARM64
    int flags = MAP_PRIVATE | MAP_ANON;
#if defined(__APPLE__)
    flags |= MAP_JIT;
#endif
    void *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE | PROT_EXEC, flags, -1, 0);
    if (p == MAP_FAILED) return NULL;
    *executable = true;
    return p;
#else
    *executable = false;
    return calloc(1, bytes);
#endif
}

// Code writes can nest (a page invalidation during translation patches old blocks).
static void write_begin(jit_t *j)
{
#if JIT_HOST_ARM64 && defined(__APPLE__)
    if (j->executable && j->write_depth++ == 0) pthread_jit_write_protect_np(0);
#else
    (void)j;
#endif
}

static void write_end(jit_t *j, uint32_t *start, size_t words)
{
#if JIT_HOST_ARM64
#if defined(__APPLE__)
    if (j->executable && --j->write_depth == 0) pthread_jit_write_protect_np(1);
    sys_icache_invalidate(start, words * 4);
#else
    (void)j;
    __builtin___clear_cache((char *)start, (char *)(start + words));
#endif
#else
    (void)j; (void)start; (void)words;
#endif
}

/* ------------------------------------------------------------------ */
/* Block cache                                                         */
/* ------------------------------------------------------------------ */

static jc_entry_t *jc_slot(cpu_t *c, uint32_t lin) { return &c->jc[(lin + (lin >> 12)) & (JC_SIZE - 1)]; }
static uint32_t hash_phys(uint32_t a) { return (a * 2654435761u) >> (32 - TABLE_BITS); }

static entry_t *lookup(jit_t *j, uint32_t phys, uint32_t mode, uint32_t eip, uint32_t cs_base)
{
    for (uint32_t i = j->bucket[hash_phys(phys)]; i; i = j->pool[i - 1].next) {
        entry_t *e = &j->pool[i - 1];
        if (e->phys == phys && e->mode == mode && e->eip == eip && e->cs_base == cs_base) return e;
    }
    return NULL;
}

// Bits for the 64-byte chunks covering [off, off + len) within a page.
static uint64_t chunk_mask(uint32_t off, uint32_t len)
{
    uint32_t a = off >> 6, b = (off + len - 1) >> 6;
    uint64_t hi = b >= 63 ? ~0ull : ((1ull << (b + 1)) - 1);
    return hi & ~((1ull << a) - 1);
}

// Writes to a code page must take the slow path (so they can invalidate): take
// write permission for it out of every CPU's fast TLB.
static void add_code_page(jit_t *j, uint32_t pg)
{
    if (j->bus->page_flags[pg] & PG_CODE) return;
    mem_set_code_page(j->bus, pg << MEM_PAGE_SHIFT, true);
    for (int i = 0; i < j->n_cpus; i++) cpu_ftlb_drop_writes(j->cpus[i], pg);
}

static void on_map_change(void *opaque)
{
    jit_t *j = opaque;
    for (int i = 0; i < j->n_cpus; i++) cpu_ftlb_flush(j->cpus[i]);
}

static void register_cpu(jit_t *j, cpu_t *cpu)
{
    for (int i = 0; i < j->n_cpus; i++) if (j->cpus[i] == cpu) return;
    if (j->n_cpus < (int)(sizeof j->cpus / sizeof j->cpus[0])) j->cpus[j->n_cpus++] = cpu;
    cpu_ftlb_flush(cpu);
}

// Register a translated block: hash bucket, page lists, code chunks.
static entry_t *insert(jit_t *j, uint32_t phys, uint32_t mode, uint32_t eip, uint32_t cs_base,
                       const uint32_t pages[2], int n_pages,
                       const jit_block_info *info)
{
    uint32_t idx = j->n_entries++;
    entry_t *e = &j->pool[idx];
    uint32_t h = hash_phys(phys);
    *e = (entry_t){ .phys = phys, .mode = mode, .eip = eip, .cs_base = cs_base, .next = j->bucket[h],
                    .n_pages = (uint8_t)n_pages,
                    .valid = true, .info = *info };
    j->bucket[h] = idx + 1;
    uint32_t off = phys & 0xFFFu, len = info->guest_bytes ? info->guest_bytes : 1;
    for (int k = 0; k < n_pages; k++) {
        uint32_t pg = pages[k] >> MEM_PAGE_SHIFT;
        e->page[k] = pg;
        e->page_next[k] = j->page_head[pg];
        j->page_head[pg] = idx + 1;
        if (k == 0) j->code_bits[pg] |= chunk_mask(off, off + len > 0x1000 ? 0x1000 - off : len);
        else        j->code_bits[pg] |= chunk_mask(0, off + len - 0x1000);
        add_code_page(j, pg);
    }
    return e;
}

// Take a block out of the cache. Code that still jumps to it (chained blocks) is sent back to the
// dispatcher instead: the block's first word becomes a jump to code that stores its eip and leaves.
static void remove_entry(jit_t *j, entry_t *e)
{
    uint32_t idx = (uint32_t)(e - j->pool) + 1;
    uint32_t *pp = &j->bucket[hash_phys(e->phys)];
    while (*pp && *pp != idx) pp = &j->pool[*pp - 1].next;
    if (*pp) *pp = e->next;
    e->valid = false;
    j->inval_blocks++;
    for (int i = 0; i < j->n_cpus; i++) {                    // the dispatcher trusts the jump cache
        jc_entry_t *je = jc_slot(j->cpus[i], e->cs_base + e->eip);
        if (je->body == e->info.code) memset(je, 0, sizeof *je);
    }
#if JIT_HOST_ARM64
    if (j->executable) {
        write_begin(j);
        uint32_t *code = (uint32_t *)e->info.code;
        *code = a64_enc_b((int32_t)(e->info.stale - code));
        write_end(j, code, 1);
    }
#endif
}

static void invalidate_page(jit_t *j, uint32_t pg)
{
    for (uint32_t i = j->page_head[pg]; i; ) {
        entry_t *e = &j->pool[i - 1];
        i = e->page_next[e->page[0] == pg ? 0 : 1];
        if (e->valid) remove_entry(j, e);
    }
    j->page_head[pg] = 0;
    j->code_bits[pg] = 0;
    mem_set_code_page(j->bus, pg << MEM_PAGE_SHIFT, false);
    j->inval_pages++;
}

void jit_flush(jit_t *j)
{
    j->flush_other++;
    j->flush_gen++;
    for (uint32_t i = 0; i < j->n_entries; i++) {
        entry_t *e = &j->pool[i];
        for (int k = 0; k < e->n_pages; k++) {
            j->page_head[e->page[k]] = 0;
            j->code_bits[e->page[k]] = 0;
            mem_set_code_page(j->bus, e->page[k] << MEM_PAGE_SHIFT, false);
        }
    }
    memset(j->bucket, 0, sizeof(uint32_t) * TABLE_SIZE);
    j->n_entries = 0;
    for (int i = 0; i < j->n_cpus; i++) memset(j->cpus[i]->jc, 0, sizeof j->cpus[i]->jc);   // bodies are reused
    j->top = j->buf + j->stub_words;
    j->arena_cur = j->arena_head;
    if (j->arena_head) j->arena_head->used = 0;
}

static jit_hrec_t *arena_alloc(jit_t *j)
{
    if (!j->arena_cur) {
        j->arena_head = j->arena_cur = calloc(1, sizeof(arena_chunk_t));
        if (!j->arena_cur) return NULL;
    }
    if (j->arena_cur->used == ARENA_CHUNK) {
        if (!j->arena_cur->next && !(j->arena_cur->next = calloc(1, sizeof(arena_chunk_t))))
            return NULL;
        j->arena_cur = j->arena_cur->next;
        j->arena_cur->used = 0;
    }
    return &j->arena_cur->recs[j->arena_cur->used++];
}

// The bus calls this before a write to a page holding translated code. Only writes
// that touch a 64-byte chunk with code in it invalidate (the page's blocks).
static bool on_code_write(void *opaque, uint32_t addr, uint32_t len)
{
    jit_t *j = opaque;
    uint32_t pg = addr >> MEM_PAGE_SHIFT;
    if (!(j->code_bits[pg] & chunk_mask(addr & 0xFFFu, len ? len : 1))) return false;
    invalidate_page(j, pg);
    return true;
}

/* ------------------------------------------------------------------ */
/* Translation                                                         */
/* ------------------------------------------------------------------ */

/* Register use in generated code:
 *   x19        cpu_t* (set up by the entry stub)
 *   w21..w28   the guest's EAX ECX EDX EBX ESP EBP ESI EDI, always, across blocks too. cpu_t.gpr is
 *              only current outside generated code: the stubs that call C write the registers back
 *              first (C reads them, and faults longjmp out) and reload them where C may change them.
 *              Upper halves are always zero.
 *   w20        S_EA, callee-saved
 *   w17 w6 w7 w8   S_A S_B S_R S_X: values that survive C calls, because the stubs save them
 *   w9..w12    short-lived scratch, never live across a C call (x11 holds a fast-TLB addend between
 *              rmw_read and rmw_write)
 *   x0..x4     helper arguments / return value, x16 helper address
 * The x87 code uses w0..w17 freely, except that S_A holds the address until it is used. */
enum { R_CPU = 19, S_EA = 20, S_A = 17, S_B = 6, S_R = 7, S_X = 8,
       T0 = 9, T1 = 10, R_CALL = 16 };
#define HOST(r) (21 + (int)(r))

#define FRAME_SIZE 144      // x19..x28, x30, then the stubs' save area
#define FRAME_SAVE 96

// Forward branch whose target is patched later.
typedef struct { uint32_t *site; uint32_t word; } fixup_t;

/* Rarely executed code (misses of the fast TLB, exits through the dispatcher...) is collected while
 * a block is translated and emitted behind it, so the common path runs straight. */
typedef enum { COLD_READ, COLD_WRITE, COLD_SMC, COLD_RET, COLD_EXIT, COLD_DYN, COLD_CHAIN, COLD_FPU, COLD_HELPER, COLD_SIMD } cold_kind_t;
// What a store's slow path has to do, when it hit translated code, before leaving the block:
typedef enum {
    TAIL_NONE,      // nothing: the store is the instruction's last action
    TAIL_ESP,       // ESP = S_X (push)
    TAIL_CC,        // record the lazy flags (read-modify-write instructions)
    TAIL_LATER,     // the instruction isn't done: the main path checks smc_hit when it is
    TAIL_IGNORE,    // the instruction ends the block anyway
} tail_t;
typedef struct {
    uint8_t   kind, n, tail;
    bool      rmw, sti;
    int8_t    addr, val, size;           // registers
    int8_t    cc_dst, cc_src1, cc_src2;
    uint8_t   cc_op;
    uint8_t   vx, vm;                    // ctx_t.vx, vm where the code goes on: calls lose the V registers
    fixup_t   site[4];
    uint32_t *back;                      // where to go on
    uint32_t *slot;                      // COLD_EXIT: the chain slot, or NULL
    uint32_t  eip, next;                 // this instruction / where the block is left to
    const jit_hrec_t *rec;               // COLD_FPU
    int       sl;                        // COLD_FPU, COLD_SIMD: its list of branches (jit_t.sl)
} cold_t;
#define MAX_COLD (MAX_BLOCK_INSNS * 5 + 8)

#define LOOKAHEAD 16
typedef struct { bool valid; uint32_t eip; int len; insn_t in; } la_t;

typedef struct {
    emit_t     e;
    jit_t     *j;
    cpu_t     *cpu;        // for fetching guest code
    uint32_t   eip;        // guest eip of the instruction being translated
    bool       code32;     // 32-bit code segment
    bool       ss32;       // 32-bit stack segment
    bool       user;       // CPL 3 (part of the block key): picks the fast-TLB permission tags
    bool       cpl0;       // real mode or CPL 0 (part of the block key)
    bool       flat;       // DS, ES and SS have base 0 (part of the block key)
    bool       sti;        // the previous instruction was STI: exits must look for interrupts
    uint32_t   cs_base;    // CS base the block was translated under
    uint32_t   lin_page;   // linear page of the block (chained targets must be in it)
    int        cc_known;   // cc_op describing the flag fields in cpu_t (0 = unknown, CC_IN_EFLAGS)
    int        nz;         // K_* + 1 when the ARM flags still hold the current x86 flags, else 0
    uint8_t    nz_mask;    // conditions (cond >> 1) that can be read from them
    uint8_t    vx, vm;     // XMM / MMX registers whose value is also in a V register (jit_simd.h)
    uint8_t    simd;       // SIMD_*: what earlier instructions of the block have already checked
    uint32_t   mode;       // block_mode() the block is translated under
    bool       dyn_exit;   // block ends with a computed eip (ret, indirect jmp/call) or has several exits
    bool       wrote_mem;  // the current instruction needs a check for self-modified code at its end
    int        side_exits; // taken branches the block continues past
    jit_exit_t exit;
    uint32_t   insns, bytes;
    cold_t    *cold;
    int        n_cold;
    la_t      *la;         // decoded instructions by address (lookahead)
} ctx_t;

#define CC_IN_EFLAGS CC_OP__COUNT                            // cc_known: cc_op is CC_OP_EFLAGS

typedef enum { ST_NEXT, ST_END, ST_FAIL, ST_INVALID } step_t;

/* ---- C helpers called from generated code ---- */
// Slow paths of generated memory accesses; each refills the fast TLB for next time.
static uint32_t h_read(cpu_t *cpu, uint32_t lin, uint32_t size)
{
    uint32_t v = cpu_read_lin(cpu, lin, (int)size);
    cpu_ftlb_fill(cpu, lin, false);
    return v;
}
// Notes in cpu->smc_hit when the write modified translated code: the block then
// stops after the current instruction so the next one is fetched again.
static void h_write(cpu_t *cpu, uint32_t lin, uint32_t val, uint32_t size)
{
    struct mem_bus *bus = cpu->mem;
    bus->code_written = false;
    cpu_write_lin(cpu, lin, val, (int)size);
    if (bus->code_written) cpu->smc_hit = true;
    else cpu_ftlb_fill(cpu, lin, true);
}
static uint32_t h_cond(cpu_t *cpu, uint32_t cond)
{
    return cpu_eval_cond(cpu, (int)cond) ? 1u : 0u;
}

/* ---- emit helpers ---- */
// Does this instruction (of those we generate) change the ARM condition flags? Calls count.
static bool sets_nzcv(uint32_t w)
{
    uint32_t cls = w & 0x1F000000u;
    if (cls == 0x11000000u || cls == 0x0B000000u) return w & 0x20000000u;                   // ADDS/SUBS
    if (cls == 0x0A000000u || (w & 0x1F800000u) == 0x12000000u) return (w & 0x60000000u) == 0x60000000u;   // ANDS
    return (w & 0xFC000000u) == 0x94000000u || (w & 0xFFFFFC1Fu) == 0xD63F0000u;            // BL, BLR
}
static void emit(ctx_t *c, uint32_t w) { if (sets_nzcv(w)) c->nz = 0; a64_emit(&c->e, w); }
static void mov_imm(ctx_t *c, int rd, uint32_t v) { a64_mov_imm32(&c->e, rd, v); }
static void ld(ctx_t *c, int rt, uint32_t off) { emit(c, a64_enc_ldr_w(rt, R_CPU, off)); }
static void st(ctx_t *c, int rt, uint32_t off) { emit(c, a64_enc_str_w(rt, R_CPU, off)); }
static void mov(ctx_t *c, int rd, int rm) { if (rd != rm) emit(c, a64_enc_mov_w(rd, rm)); }

static void finish_dyn(ctx_t *c, int r);
static uint32_t block_mode(const cpu_t *cpu);
#define MODE_FLAT  8u         // block_mode(): DS, ES and SS have base 0
#define MODE_CPL0  16u        // privileged instructions are allowed
#define MODE_VALID 0x100u

static fixup_t branch_fwd(ctx_t *c, uint32_t word)
{
    fixup_t f = { c->e.p, word };
    emit(c, word);
    return f;
}

static uint32_t with_target(uint32_t word, int32_t words)
{
    if ((word & 0x7C000000u) == 0x14000000u) return a64_enc_b(words);
    return (word & ~(0x7FFFFu << 5)) | (((uint32_t)words & 0x7FFFFu) << 5);
}

// Point a forward branch (B, B.cond, CBZ, CBNZ) at the current position.
static void patch_here(ctx_t *c, fixup_t f)
{
    if (c->e.overflow || f.site >= c->e.end) return;   // block is discarded anyway
    *f.site = with_target(f.word, (int32_t)(c->e.p - f.site));
}
static void patch_b_here(ctx_t *c, fixup_t f) { patch_here(c, f); }

// Emit a branch to already generated code.
static void branch_to(ctx_t *c, uint32_t word, const uint32_t *target)
{
    emit(c, with_target(word, (int32_t)(target - c->e.p)));
}

static cold_t *cold_new(ctx_t *c, cold_kind_t kind)
{
    static cold_t spare;
    cold_t *k = &spare;
    if (c->n_cold < MAX_COLD) k = &c->cold[c->n_cold++];
    else c->e.overflow = true;                               // cannot happen; discard the block
    *k = (cold_t){ .kind = (uint8_t)kind, .eip = c->eip, .vx = c->vx, .vm = c->vm };
    return k;
}

// Leave the block for the dispatcher. exit_code: through the shared stub, w0 = code.
static void leave(ctx_t *c, uint32_t eip, jit_exit_t exit)
{
    mov_imm(c, T0, eip);
    emit(c, a64_enc_movz(0, (uint16_t)exit, 0));
    branch_to(c, a64_enc_b(0), c->j->stub_exit_eip);
}

static void finish_at(ctx_t *c, uint32_t eip, jit_exit_t exit)
{
    leave(c, eip, exit);
    c->exit = exit;
}

// End the block at a known eip.
static void finish(ctx_t *c, jit_exit_t exit) { finish_at(c, c->eip, exit); }

/* ---- block chaining ----
 * A direct jump (jmp/call rel, both sides of jcc/loop, falling off a full block)
 * to an eip in the block's own linear page ends with a chainable exit:
 *
 *       if (--chain_budget <= 0) goto plain       (dispatcher bookkeeping, time slices)
 *   slot: b unlinked                               <- patched to "b <next block's code>"
 *   ... behind the block:
 *   unlinked: chain_from = &slot
 *   plain: eip = target, return JIT_EXIT_OK
 *
 * Whatever wants the CPU back in the dispatcher (an interrupt, exit_request) takes the budget away
 * (cpu_kick), so that one test covers everything. The exception is an interrupt that was already
 * waiting when STI enables it: exits after an STI look at intr_line.
 * The dispatcher patches the slot once it has the next block. Same-page targets
 * keep chains valid in every address space: the target's physical address is a
 * fixed offset from the source block's, and invalidating a page drops both.
 * Invalidated targets have their first word turned into a jump to code that stores their
 * eip and leaves (jit_block_info.stale). */
static void exit_checks(ctx_t *c, cold_t *k)
{
    if (c->sti) {
        emit(c, a64_enc_ldrb(T1, R_CPU, OFF_INTR_LINE));
        k->site[k->n++] = branch_fwd(c, a64_enc_cbnz_w(T1, 0));
    }
    ld(c, T1, OFF_CHAIN_BUDGET);
    emit(c, a64_enc_subs_imm(T1, T1, 1));
    st(c, T1, OFF_CHAIN_BUDGET);
    k->site[k->n++] = branch_fwd(c, a64_enc_bcond(A64_LE, 0));
}

static void finish_chain(ctx_t *c, uint32_t eip)
{
    c->exit = JIT_EXIT_OK;
    if (!c->j->chaining || c->j->single_step) { finish_at(c, eip, JIT_EXIT_OK); return; }
    if (((c->cs_base + eip) & ~0xFFFu) != c->lin_page) {
        // Another page: its physical address depends on the address space, so no
        // permanent link; the jump cache (keyed by linear address) finds it instead.
        bool dyn = c->dyn_exit;
        mov_imm(c, S_B, eip);                                // S registers are dead at a block exit
        finish_dyn(c, S_B);
        c->dyn_exit = dyn;
        return;
    }
    cold_t *k = cold_new(c, COLD_EXIT);
    k->next = eip;
    exit_checks(c, k);
    k->slot = c->e.p;
    emit(c, a64_enc_b(0));
}

// rd = rn + imm (any 32-bit imm, may use T1)
static void add_const(ctx_t *c, int rd, int rn, uint32_t imm)
{
    if (imm == 0)              mov(c, rd, rn);
    else if (imm < 4096)       emit(c, a64_enc_add_imm(rd, rn, imm));
    else if (-imm < 4096)      emit(c, a64_enc_sub_imm(rd, rn, -imm));
    else { mov_imm(c, T1, imm); emit(c, a64_enc_alu(A64_OP_ADD, rd, rn, T1)); }
}

/* End the block at a computed eip held in register `r` (ret, indirect jmp/call).
 * With the jump cache: after the same checks as a chained exit, look the target's
 * linear address up in cpu->jc (hash: lin + lin >> 12, 12 bits) and, when its lin
 * and mode match this block's mode (near transfers keep the mode), branch straight
 * to the cached code. Otherwise return to the dispatcher, which fills the entry. */
static void finish_dyn(ctx_t *c, int r)
{
    c->dyn_exit = true;
    c->exit = JIT_EXIT_OK;
    cold_t *k = cold_new(c, COLD_DYN);
    k->val = (int8_t)r;
    if (!c->j->jump_cache || c->j->single_step) { k->site[k->n++] = branch_fwd(c, a64_enc_b(0)); return; }
    exit_checks(c, k);
    add_const(c, T0, r, c->cs_base);                         // w9 = linear target
    emit(c, a64_enc_alu_lsr(A64_OP_ADD, T1, T0, T0, 12));
    emit(c, a64_enc_ubfx(T1, T1, 0, 12));
    emit(c, a64_enc_ldr_x(11, R_CPU, OFF_JC_BASE));
    emit(c, a64_enc_add_x_lsl(11, 11, T1, 4));
    emit(c, a64_enc_ldp_off(12, 11, 11, 0));                 // lin | mode << 32, code
    emit(c, a64_enc_movk_x(T0, (uint16_t)c->mode, 2));
    emit(c, a64_enc_cmp_x(12, T0));
    k->site[k->n++] = branch_fwd(c, a64_enc_bcond(A64_NE, 0));
    emit(c, a64_enc_br(11));
}

// Call a C helper: x0 = cpu is set by the stub; other arguments must already be in place. The stubs
// keep S_A, S_B, S_R and S_X; only those that need it see and change the guest registers.
static void bl_to(ctx_t *c, const uint32_t *target)
{
    emit(c, a64_enc_bl((int32_t)(target - c->e.p)));
    c->vx = c->vm = 0;
}

static void call(ctx_t *c, const void *fn)
{
    a64_mov_imm64(&c->e, R_CALL, (uint64_t)(uintptr_t)fn);
    bl_to(c, fn == (const void *)fpu_jit_reg ? c->j->stub_call_gpr : c->j->stub_call);
}

/* ---- inline memory fast path ----
 * Look the linear address in `addr` up in the fast TLB (cpu.h). On a hit, x11 =
 * host address - linear address and execution falls through; misses branch to
 * fixups the caller points at the slow path. The tag is compared with the page of the
 * access's last byte, so an access that crosses a page misses. Uses w10..w12 only. */
static int ftlb_lookup(ctx_t *c, int addr, int size, bool write, fixup_t miss[2])
{
    int last = addr;
    emit(c, a64_enc_ubfx(T1, addr, 12, 10));                 // index
    emit(c, a64_enc_ldr_x(11, R_CPU, OFF_FTLB_BASE));
    emit(c, a64_enc_add_x_lsl(11, 11, T1, 5));
    emit(c, a64_enc_ldr_w(12, 11, 4u * (uint32_t)((c->user ? 2 : 0) + (write ? 1 : 0))));
    if (size > 1) { emit(c, a64_enc_add_imm(T1, addr, (uint32_t)size - 1)); last = T1; }
    emit(c, a64_enc_alu_lsr(A64_OP_SUBS, A64_ZR, 12, last, 12));
    miss[0] = branch_fwd(c, a64_enc_bcond(A64_NE, 0));
    emit(c, a64_enc_ldr_x(11, 11, 16));                      // addend
    return 1;
}

static cold_t *mem_cold(ctx_t *c, cold_kind_t kind, int addr, int size, bool write)
{
    fixup_t miss[2];
    int n = 1;
    if (c->j->fastmem) n = ftlb_lookup(c, addr, size, write, miss);
    else miss[0] = branch_fwd(c, a64_enc_b(0));
    cold_t *k = cold_new(c, kind);
    k->n = (uint8_t)n;
    k->site[0] = miss[0];
    k->addr = (int8_t)addr;
    k->size = (int8_t)size;
    return k;
}

// rd = guest memory[addr], size bytes, zero-extended.
static void call_read(ctx_t *c, int addr, int size, int rd)
{
    cold_t *k = mem_cold(c, COLD_READ, addr, size, false);
    k->val = (int8_t)rd;
    emit(c, a64_enc_ldr_uxtw(size, rd, 11, addr));
    k->back = c->e.p;
}

static cold_t *call_write(ctx_t *c, int addr, int val, int size, tail_t tail)
{
    cold_t *k = mem_cold(c, COLD_WRITE, addr, size, true);
    k->val = (int8_t)val;
    k->tail = (uint8_t)tail;
    emit(c, a64_enc_str_uxtw(size, val, 11, addr));
    k->back = c->e.p;
    if (tail == TAIL_LATER) c->wrote_mem = true;
    return k;
}

// Read-modify-write: one lookup (with write permission) for both. x11 stays the addend in between;
// 0 after the slow path, which sends the write there as well.
static void rmw_read(ctx_t *c, int addr, int size, int rd)
{
    cold_t *k = mem_cold(c, COLD_READ, addr, size, true);
    k->val = (int8_t)rd;
    k->rmw = true;
    emit(c, a64_enc_ldr_uxtw(size, rd, 11, addr));
    k->back = c->e.p;
}

static cold_t *rmw_write(ctx_t *c, int addr, int val, int size, tail_t tail)
{
    cold_t *k = cold_new(c, COLD_WRITE);
    k->n = 1;
    k->site[0] = branch_fwd(c, a64_enc_cbz_x(11, 0));
    k->addr = (int8_t)addr;
    k->val = (int8_t)val;
    k->size = (int8_t)size;
    k->tail = (uint8_t)tail;
    emit(c, a64_enc_str_uxtw(size, val, 11, addr));
    k->back = c->e.p;
    c->nz = 0;                                               // the slow path is a call
    if (tail == TAIL_LATER) c->wrote_mem = true;
    return k;
}

/* ---- lookahead ---- */

// The instruction at eip if it lies completely in the block's page, else NULL. No side effects.
static const la_t *decode_at(ctx_t *c, uint32_t eip)
{
    la_t *l = &c->la[eip % LOOKAHEAD];
    if (l->valid && l->eip == eip) return l;
    uint32_t lin = c->cs_base + eip;
    if ((lin & ~0xFFFu) != c->lin_page) return NULL;
    uint32_t left = 0x1000u - (lin & 0xFFFu);
    uint8_t bytes[X86_MAX_INSN_LEN];
    size_t got = cpu_fetch(c->cpu, lin, bytes, left < sizeof bytes ? left : sizeof bytes, false);
    l->valid = false;
    l->len = decode_insn(bytes, got, c->code32, &l->in);
    if (l->len == 0) return NULL;
    l->eip = eip;
    l->valid = true;
    return l;
}

// Address of the next instruction (IP wraps at 64 KB in 16-bit code).
static uint32_t seq_eip(const ctx_t *c, const insn_t *in)
{
    uint32_t v = c->eip + in->len;
    return c->code32 ? v : (v & 0xFFFF);
}

// If the next instruction (in this block) tests a condition, which one? Else -1.
static int next_cond(ctx_t *c, const insn_t *in)
{
    if (!c->j->flag_opt || c->j->single_step || c->sti || c->insns + 1 >= MAX_BLOCK_INSNS) return -1;
    const la_t *l = decode_at(c, seq_eip(c, in));
    return l && (l->in.op == OP_JCC || l->in.op == OP_SETCC || l->in.op == OP_CMOVCC) ? l->in.cond : -1;
}

// Can anything see the flags `in` sets? Not if a later instruction of this block sets all of them,
// and everything up to and including that one works on registers only: such instructions can't
// fault, call C or leave the block, so there is no point where the flags could be looked at.
static bool flags_live(ctx_t *c, const insn_t *in)
{
    if (!c->j->flag_opt || c->j->single_step || c->sti) return true;
    uint32_t eip = seq_eip(c, in);
    for (uint32_t k = 1; k <= 8 && c->insns + k < MAX_BLOCK_INSNS; k++) {
        const la_t *l = decode_at(c, eip);
        if (!l || l->in.lock) return true;
        const insn_t *n = &l->in;
        bool regs = n->dst.kind == OPK_REG && (n->src.kind == OPK_REG || n->src.kind == OPK_IMM);
        switch (n->op) {
        case OP_ADD: case OP_SUB: case OP_CMP: case OP_AND: case OP_OR: case OP_XOR: case OP_TEST:
            return !regs;
        case OP_NEG:
            return n->dst.kind != OPK_REG;
        case OP_SHL: case OP_SHR: case OP_SAR:
            return !(c->j->inline_alu && n->dst.kind == OPK_REG && n->src.kind == OPK_IMM && (n->imm & 31u));
        case OP_MOV: case OP_MOVZX: case OP_MOVSX: case OP_XCHG:
            if (!regs) return true;
            break;
        case OP_LEA:
            if (n->dst.kind != OPK_REG) return true;
            break;
        case OP_NOT:
            if (n->dst.kind != OPK_REG) return true;
            break;
        case OP_NOP:
            if (n->rep) return true;
            break;
        default:
            return true;
        }
        eip += (uint32_t)l->len;
        if (!c->code32) eip &= 0xFFFF;
    }
    return true;
}

/* ---- inline flag evaluation ----
 * Conditions come from the ARM flags when the last x86 flag-setting instruction left them there
 * (c->nz), else, when the translator knows which lazy-flag op is current (c->cc_known), from
 * the stored fields with one ARM64 compare, else from C.
 * Narrow ops are shifted to the top of the register first, so N/Z/C/V describe the 8/16-bit
 * operation exactly:
 *   SUB/CMP/NEG  CMP  src1, src2   (ARM C = !borrow, so x86 B = LO)
 *   ADD          CMN  src1, src2   (ARM C = carry,   so x86 B = HS)
 *   LOGIC        TST  dst, dst     (C = V = 0, as x86 leaves CF = OF = 0)
 *   anything     TST  dst, dst     for ZF/SF conditions only
 * Everything else (parity, ADC/SBB/INC/DEC/shift conditions on CF/OF) calls C. */
enum { K_ADD, K_ADC, K_SUB, K_SBB, K_LOGIC, K_INC, K_DEC, K_SHL, K_SHR, K_SAR, K_MUL,
       K_BIT };     // (only for set_nz: the carry was tested as a bit, B = NE)

// Condition groups (cond >> 1): O B E BE S P L LE.
#define NZ_ALL    0xDFu       // all but P
#define NZ_ADD    0xD7u       // not BE: CF || ZF has no ARM twin after CMN
#define NZ_UNSGN  0x0Eu       // B E BE
#define NZ_RESULT 0x14u       // E S
#define NZ_INCDEC 0xD5u       // all but P, B and BE (CF is the old one)

static void set_nz(ctx_t *c, int kind, uint8_t mask)
{
    c->nz = c->j->inline_flags ? kind + 1 : 0;
    c->nz_mask = mask;
}

// ARM condition for x86 condition `cond` after a compare for an op of this kind.
static int arm_cond(int kind, int cond)
{
    static const int8_t MAP[8] = { A64_VS, A64_LO, A64_EQ, A64_LS, A64_MI, -1, A64_LT, A64_LE };
    int base = (cond & 15) >> 1, arm = MAP[base];
    if (base == 1 && kind != K_SUB) arm = A64_HS;            // ADD: carry out. LOGIC: C is 0, never true
    if (kind == K_BIT) arm = A64_NE;
    if (base == 3 && kind == K_LOGIC) arm = A64_EQ;          // CF = 0
    return (cond & 1) ? (arm ^ 1) : arm;
}

// Set the ARM flags from registers for a condition that comes next: a, b zero-extended operands,
// r the result (for LOGIC and result-only kinds: zero-extended or 32 bits).
static void nz_from_regs(ctx_t *c, int kind, int size, int a, int b, int r, int cond)
{
    if (cond < 0 || !c->j->inline_flags) return;
    int base = (cond & 15) >> 1, sh = 32 - 8 * size;
    if (base == 5) return;
    if (kind == K_SUB) {
        if (!sh || ((NZ_UNSGN >> base) & 1)) {
            emit(c, a64_enc_cmp_w(a, b));
            set_nz(c, K_SUB, sh ? NZ_UNSGN : NZ_ALL);
        } else {
            emit(c, a64_enc_lsl_imm(T0, a, sh));
            emit(c, a64_enc_alu_lsl(A64_OP_SUBS, A64_ZR, T0, b, sh));
            set_nz(c, K_SUB, NZ_ALL);
        }
    } else if (kind == K_ADD) {
        if (sh) { emit(c, a64_enc_lsl_imm(T0, a, sh)); a = T0; }
        emit(c, a64_enc_alu_lsl(A64_OP_ADDS, A64_ZR, a, b, sh));
        set_nz(c, K_ADD, NZ_ADD);
    } else {
        if (sh) { emit(c, a64_enc_lsl_imm(T0, r, sh)); r = T0; }
        emit(c, a64_enc_tst_w(r, r));
        set_nz(c, kind, kind == K_LOGIC ? NZ_ALL : NZ_RESULT);
    }
}

// The ARM condition that is true when x86 condition `cond` is (setting the ARM flags if needed).
static int emit_cond(ctx_t *c, int cond)
{
    int base = (cond & 15) >> 1;
    if (c->j->inline_flags) {
        if (c->nz && ((c->nz_mask >> base) & 1)) return arm_cond(c->nz - 1, cond);
        if (c->cc_known > 0 && c->cc_known < CC_OP__COUNT) {
            int idx = c->cc_known - 1, kind = idx / 3, sh = 32 - (8 << (idx % 3));
            uint32_t mask = kind == K_SUB || kind == K_LOGIC ? NZ_ALL : kind == K_ADD ? NZ_ADD : NZ_RESULT;
            if ((mask >> base) & 1) {
                if (kind == K_SUB || kind == K_ADD) {
                    emit(c, a64_enc_ldp_w(T0, T1, R_CPU, OFF_CC_SRC1));
                    if (sh) emit(c, a64_enc_lsl_imm(T0, T0, sh));
                    emit(c, a64_enc_alu_lsl(kind == K_SUB ? A64_OP_SUBS : A64_OP_ADDS, A64_ZR, T0, T1, sh));
                } else {
                    ld(c, T0, OFF_CC_DST);
                    if (sh) emit(c, a64_enc_lsl_imm(T0, T0, sh));
                    emit(c, a64_enc_tst_w(T0, T0));
                }
                set_nz(c, kind, (uint8_t)mask);
                return arm_cond(kind, cond);
            }
        }
    }
    static const uint16_t BITS[8] = { EFL_OF, EFL_CF, EFL_ZF, EFL_CF | EFL_ZF, EFL_SF, EFL_PF, 0, 0 };
    if (c->j->inline_flags && c->cc_known == CC_IN_EFLAGS && BITS[base]) {
        ld(c, T0, OFF_EFLAGS);
        emit(c, a64_enc_movz(T1, BITS[base], 0));
        emit(c, a64_enc_tst_w(T0, T1));
        return (cond & 1) ? A64_EQ : A64_NE;
    }
    emit(c, a64_enc_movz(1, (uint16_t)cond, 0));
    call(c, (const void *)h_cond);
    emit(c, a64_enc_cmp_imm(0, 0));
    return A64_NE;
}

// rd = carry flag (0/1): inline for the common known ops, else a stub that looks at cc_op.
static void get_cf(ctx_t *c, int rd)
{
    int kind = c->cc_known > 0 && c->cc_known < CC_OP__COUNT ? (c->cc_known - 1) / 3 : -1;
    if ((c->nz && (c->nz_mask & 2)) || kind == K_SUB || kind == K_ADD) {
        emit(c, a64_enc_cset(rd, emit_cond(c, 2)));
    } else if (kind == K_LOGIC) {
        emit(c, a64_enc_mov_w(rd, A64_ZR));
    } else if (kind == K_INC || kind == K_DEC || kind == K_MUL) {
        ld(c, rd, OFF_CC_SRC1);                              // the CF INC/DEC preserved; MUL's overflow
    } else {
        bl_to(c, c->j->stub_cf);
        mov(c, rd, 0);
    }
}

/* ---- guest register access by size ---- */
// Byte registers 4..7 are AH CH DH BH: byte 1 of EAX..EBX.
static void ld_reg(ctx_t *c, int rd, int r, int size)       // zero-extended
{
    if (size == 4)      mov(c, rd, HOST(r));
    else if (size == 2) emit(c, a64_enc_uxth(rd, HOST(r)));
    else if (r < 4)     emit(c, a64_enc_uxtb(rd, HOST(r)));
    else                emit(c, a64_enc_ubfx(rd, HOST(r - 4), 8, 8));
}

static void st_reg(ctx_t *c, int rs, int r, int size)
{
    if (size == 4)      mov(c, HOST(r), rs);
    else if (size == 2) emit(c, a64_enc_bfi(HOST(r), rs, 0, 16));
    else if (r < 4)     emit(c, a64_enc_bfi(HOST(r), rs, 0, 8));
    else                emit(c, a64_enc_bfi(HOST(r - 4), rs, 8, 8));
}

/* ---- effective address ---- */
// rd = rn + base of a segment.
static void add_seg(ctx_t *c, int rd, int rn, int seg)
{
    if (seg == S_CS) { add_const(c, rd, rn, c->cs_base); return; }
    if (c->flat && seg <= S_DS) { mov(c, rd, rn); return; }
    ld(c, T0, OFF_SEG_BASE(seg));
    emit(c, a64_enc_alu(A64_OP_ADD, rd, rn, T0));
}

// rd = offset of the memory operand.
static void emit_off(ctx_t *c, const insn_t *in, int rd)
{
    const memref_t *m = &in->mem;
    int have = -1;
    if (m->base >= 0) have = HOST(m->base);
    if (m->index >= 0) {
        if (have >= 0)     emit(c, a64_enc_alu_lsl(A64_OP_ADD, rd, have, HOST(m->index), m->shift));
        else if (m->shift) emit(c, a64_enc_lsl_imm(rd, HOST(m->index), m->shift));
        else               mov(c, rd, HOST(m->index));
        have = rd;
    }
    if (have < 0) mov_imm(c, rd, (uint32_t)m->disp);
    else          add_const(c, rd, have, (uint32_t)m->disp);
    if (in->addrsize == 2) emit(c, a64_enc_uxth(rd, rd));
}

// Linear address of the memory operand: returns the register holding it (S_EA, or a guest
// register used as it is: valid until the instruction changes that register).
static int emit_ea(ctx_t *c, const insn_t *in)
{
    const memref_t *m = &in->mem;
    if (m->base >= 0 && m->index < 0 && m->disp == 0 && in->addrsize == 4 && c->flat && m->seg <= S_DS && m->seg != S_CS)
        return HOST(m->base);
    emit_off(c, in, S_EA);
    add_seg(c, S_EA, S_EA, m->seg);
    return S_EA;
}

static bool has_mem(const insn_t *in)
{
    return in->dst.kind == OPK_MEM || in->src.kind == OPK_MEM;
}

/* ---- generic operand load/store ---- */
// The register holding the operand's value, zero-extended (a guest register itself if possible,
// else tmp), or -1. Memory operands are at the address in `ea`.
static int load_op(ctx_t *c, const insn_t *in, const operand_t *o, int ea, int tmp)
{
    switch (o->kind) {
    case OPK_REG:
        if (o->size == 4) return HOST(o->reg);
        ld_reg(c, tmp, o->reg, o->size);
        return tmp;
    case OPK_IMM: {
        uint32_t v = in->dst.size == 1 ? in->imm & 0xFF : in->dst.size == 2 ? in->imm & 0xFFFF : in->imm;
        if (v == 0) return A64_ZR;
        mov_imm(c, tmp, v);
        return tmp;
    }
    case OPK_MEM: call_read(c, ea, o->size, tmp); return tmp;
    case OPK_SEG: emit(c, a64_enc_ldrh(tmp, R_CPU, OFF_SEG_SEL(o->reg))); return tmp;
    default: return -1;
    }
}

static bool store_op(ctx_t *c, const operand_t *o, int ea, int rs, tail_t tail)
{
    switch (o->kind) {
    case OPK_REG: st_reg(c, rs, o->reg, o->size); return true;
    case OPK_MEM: call_write(c, ea, rs, o->size, tail); return true;
    default: return false;
    }
}

// Where a value for this operand can be computed: the guest register itself if it is replaced whole.
static int dest_reg(const operand_t *o, int tmp)
{
    return o->kind == OPK_REG && o->size == 4 ? HOST(o->reg) : tmp;
}

/* ---- lazy flags ---- */
static int size_idx(int size) { return size == 1 ? 0 : size == 2 ? 1 : 2; }

static void st_srcs(ctx_t *c, int src1, int src2)
{
    if (src1 >= 0 && src2 >= 0) emit(c, a64_enc_stp_w(src1, src2, R_CPU, OFF_CC_SRC1));
    else if (src1 >= 0) st(c, src1, OFF_CC_SRC1);
    else if (src2 >= 0) st(c, src2, OFF_CC_SRC2);
}

static void st_op_dst(ctx_t *c, uint32_t op, int dst)
{
    mov_imm(c, T0, op);
    emit(c, a64_enc_stp_w(T0, dst, R_CPU, OFF_CC_OP));
}

// Record cc_op and the result (the operands go through st_srcs).
static void set_cc(ctx_t *c, cc_op_t family8, int size, int dst)
{
    int op = (int)family8 + size_idx(size);
    if (c->cc_known == op) st(c, dst, OFF_CC_DST);
    else st_op_dst(c, (uint32_t)op, dst);
    c->cc_known = op;
}

static void tail_cc(cold_t *k, cc_op_t family8, int size, int dst, int src1, int src2)
{
    k->cc_op = (uint8_t)((int)family8 + size_idx(size));
    k->cc_dst = (int8_t)dst;
    k->cc_src1 = (int8_t)src1;
    k->cc_src2 = (int8_t)src2;
}

/* ---- stack ---- */
// S_X = the stack pointer (SP zero-extended on a 16-bit stack) + delta; returns the register with
// the linear address of S_X.
static int stack_ea(ctx_t *c)
{
    if (c->flat) return S_X;
    add_seg(c, S_EA, S_X, S_SS);
    return S_EA;
}

// Push the value in `val` (n = 2 or 4 bytes; not S_X or S_EA). Uses S_EA and S_X.
static void push_reg(ctx_t *c, int val, int n, tail_t tail)
{
    emit(c, a64_enc_sub_imm(S_X, HOST(R_ESP), (uint32_t)n));
    if (!c->ss32) emit(c, a64_enc_uxth(S_X, S_X));
    call_write(c, stack_ea(c), val, n, tail);
    st_reg(c, S_X, R_ESP, c->ss32 ? 4 : 2);   // update ESP only after the write
}

// ESP += imm (respecting the stack size).
static void adjust_sp(ctx_t *c, uint32_t imm)
{
    if (c->ss32) { add_const(c, HOST(R_ESP), HOST(R_ESP), imm); return; }
    add_const(c, S_X, HOST(R_ESP), imm);
    st_reg(c, S_X, R_ESP, 2);
}

// Pop n bytes into rd (not S_EA or S_X). Popping into a guest register is fine: ESP itself
// must go through a temporary.
static void pop_reg(ctx_t *c, int rd, int n)
{
    if (c->ss32 && c->flat) {
        call_read(c, HOST(R_ESP), n, rd);
    } else {
        ld_reg(c, S_X, R_ESP, c->ss32 ? 4 : 2);
        call_read(c, stack_ea(c), n, rd);
    }
    adjust_sp(c, (uint32_t)n);
}

/* ---- instruction translators ---- */

static step_t tr_mov(ctx_t *c, const insn_t *in)
{
    // Segment / control / debug register writes need system semantics.
    if (in->dst.kind != OPK_REG && in->dst.kind != OPK_MEM) return ST_FAIL;
    if (in->src.kind == OPK_CR || in->src.kind == OPK_DR) return ST_FAIL;
    int ea = has_mem(in) ? emit_ea(c, in) : -1;
    if (in->src.kind == OPK_IMM && dest_reg(&in->dst, -1) >= 0) { mov_imm(c, HOST(in->dst.reg), in->imm); return ST_NEXT; }
    int v = load_op(c, in, &in->src, ea, dest_reg(&in->dst, S_A));
    if (v < 0) return ST_FAIL;
    return store_op(c, &in->dst, ea, v, TAIL_NONE) ? ST_NEXT : ST_FAIL;
}

// ADD ADC SUB SBB CMP AND OR XOR TEST, all sizes, reg/mem/imm.
static step_t tr_alu(ctx_t *c, const insn_t *in)
{
    uint32_t opbase, sbits;
    cc_op_t cc;
    int kind;
    bool store = true, arith = true, carry = false;
    switch (in->op) {
    case OP_ADD:  opbase = A64_OP_ADD; cc = CC_OP_ADD8; kind = K_ADD; break;
    case OP_ADC:  opbase = A64_OP_ADD; cc = CC_OP_ADC8; kind = K_ADC; carry = true; break;
    case OP_SUB:  opbase = A64_OP_SUB; cc = CC_OP_SUB8; kind = K_SUB; break;
    case OP_SBB:  opbase = A64_OP_SUB; cc = CC_OP_SBB8; kind = K_SBB; carry = true; break;
    case OP_CMP:  opbase = A64_OP_SUB; cc = CC_OP_SUB8; kind = K_SUB; store = false; break;
    case OP_AND:  opbase = A64_OP_AND; cc = CC_OP_LOGIC8; kind = K_LOGIC; arith = false; break;
    case OP_OR:   opbase = A64_OP_ORR; cc = CC_OP_LOGIC8; kind = K_LOGIC; arith = false; break;
    case OP_XOR:  opbase = A64_OP_EOR; cc = CC_OP_LOGIC8; kind = K_LOGIC; arith = false; break;
    case OP_TEST: opbase = A64_OP_AND; cc = CC_OP_LOGIC8; kind = K_LOGIC; arith = false; store = false; break;
    default: return ST_FAIL;
    }
    int size = in->dst.size;
    bool to_mem = store && in->dst.kind == OPK_MEM;
    // (Stores can hit translated code and leave the block, so theirs are always recorded.)
    bool live = to_mem || flags_live(c, in);
    int cond = live ? next_cond(c, in) : -1;

    int ea = has_mem(in) ? emit_ea(c, in) : -1, a, b;
    if (carry) get_cf(c, S_X);
    if (to_mem) { rmw_read(c, ea, size, S_A); a = S_A; }
    else a = load_op(c, in, &in->dst, ea, S_A);
    int rd = store ? dest_reg(&in->dst, S_R) : S_R;

    if (!live && !store && in->src.kind != OPK_MEM && in->dst.kind != OPK_MEM) return ST_NEXT;   // CMP/TEST, unused
    if (!live && in->src.kind == OPK_IMM && size == 4 && !carry && arith && (in->imm < 4096 || -in->imm < 4096)) {
        add_const(c, rd, a, in->op == OP_ADD ? in->imm : -in->imm);
        return ST_NEXT;
    }
    b = load_op(c, in, &in->src, ea, S_B);
    if (a < 0 || b < 0) return ST_FAIL;
    if (!live) {
        if (in->op == OP_XOR && size == 4 && a == b) emit(c, a64_enc_movz(rd, 0, 0));
        else emit(c, a64_enc_alu(opbase, rd, a, b));
        if (carry) emit(c, a64_enc_alu(opbase, rd, rd, S_X));
        if (store) store_op(c, &in->dst, ea, rd, TAIL_NONE);
        return ST_NEXT;
    }
    // Nothing can fault any more unless the destination is memory: the operands can be recorded
    // before the result replaces one of them.
    if (arith && !to_mem) st_srcs(c, a, b);
    sbits = size == 4 && !carry ? (kind == K_LOGIC ? (opbase == A64_OP_AND ? 0x60000000u : 0) : 0x20000000u) : 0;
    if (in->op == OP_XOR && size == 4 && a == b) emit(c, a64_enc_movz(rd, 0, 0));
    else emit(c, a64_enc_alu(opbase | sbits, rd, a, b));
    c->nz = 0;
    if (sbits) set_nz(c, kind, kind == K_ADD ? NZ_ADD : NZ_ALL);
    if (carry) emit(c, a64_enc_alu(opbase, rd, rd, S_X));
    if (to_mem) {
        tail_cc(rmw_write(c, ea, rd, size, TAIL_CC), cc, size, rd, arith ? a : -1, arith ? b : -1);
        if (arith) st_srcs(c, a, b);
    } else if (store) {
        st_reg(c, rd, in->dst.reg, size);
    }
    set_cc(c, cc, size, rd);
    if (!c->nz && !carry && (rd != a || kind == K_LOGIC)) nz_from_regs(c, kind, size, a, b, rd, cond);
    return ST_NEXT;
}

static step_t tr_incdec(ctx_t *c, const insn_t *in)
{
    bool inc = in->op == OP_INC, to_mem = in->dst.kind == OPK_MEM;
    int size = in->dst.size;
    bool live = to_mem || flags_live(c, in);
    int cond = live ? next_cond(c, in) : -1;
    cc_op_t cc = inc ? CC_OP_INC8 : CC_OP_DEC8;
    int ea = to_mem ? emit_ea(c, in) : -1, a, rd = dest_reg(&in->dst, S_R);
    // INC/DEC preserve CF: keep the old one in cc_src1 (where it already is after another INC/DEC)
    int known = c->cc_known > 0 && c->cc_known < CC_OP__COUNT ? (c->cc_known - 1) / 3 : -1;
    bool have_cf = known == K_INC || known == K_DEC;
    if (live && !have_cf) get_cf(c, S_X);
    if (to_mem) { rmw_read(c, ea, size, S_A); a = S_A; }
    else a = load_op(c, in, &in->dst, ea, S_A);
    if (a < 0) return ST_FAIL;
    uint32_t w = inc ? a64_enc_add_imm(rd, a, 1) : a64_enc_sub_imm(rd, a, 1);
    emit(c, live && size == 4 ? w | 0x20000000u : w);
    c->nz = 0;
    if (live && size == 4) set_nz(c, K_INC, NZ_INCDEC);
    if (to_mem) tail_cc(rmw_write(c, ea, rd, size, TAIL_CC), cc, size, rd, have_cf ? -1 : S_X, -1);
    else st_reg(c, rd, in->dst.reg, size);
    if (!live) return ST_NEXT;
    if (!have_cf) st_srcs(c, S_X, -1);
    set_cc(c, cc, size, rd);
    if (!c->nz) nz_from_regs(c, K_INC, size, -1, -1, rd, cond);
    return ST_NEXT;
}

static step_t tr_notneg(ctx_t *c, const insn_t *in)
{
    bool to_mem = in->dst.kind == OPK_MEM, neg = in->op == OP_NEG;
    int size = in->dst.size;
    bool live = neg && (to_mem || flags_live(c, in));
    int ea = to_mem ? emit_ea(c, in) : -1, b, rd = dest_reg(&in->dst, S_R);
    if (to_mem) { rmw_read(c, ea, size, S_B); b = S_B; }
    else b = load_op(c, in, &in->dst, ea, S_B);
    if (b < 0) return ST_FAIL;
    if (live && !to_mem) st_srcs(c, A64_ZR, b);
    if (neg) { emit(c, a64_enc_alu(A64_OP_SUB, rd, A64_ZR, b)); c->nz = 0; }   // 0 - x, flags as SUB
    else emit(c, a64_enc_mvn_w(rd, b));                                       // NOT leaves flags alone
    if (to_mem) {
        cold_t *k = rmw_write(c, ea, rd, size, neg ? TAIL_CC : TAIL_NONE);
        if (neg) { tail_cc(k, CC_OP_SUB8, size, rd, A64_ZR, b); st_srcs(c, A64_ZR, b); }
    } else {
        st_reg(c, rd, in->dst.reg, size);
    }
    if (live) set_cc(c, CC_OP_SUB8, size, rd);
    return ST_NEXT;
}

// SHL / SHR / SAR r/m by an immediate or CL (all sizes). A zero count changes nothing,
// not even flags: with CL that is a runtime test, after which the lazy-flag op is unknown.
static step_t tr_shift(ctx_t *c, const insn_t *in)
{
    int size = in->dst.size;
    bool by_cl = in->src.kind == OPK_REG, to_mem = in->dst.kind == OPK_MEM;
    uint32_t n = in->imm & 31u;
    if (!by_cl && n == 0) return ST_NEXT;
    cc_op_t fam = in->op == OP_SHL ? CC_OP_SHL8 : in->op == OP_SHR ? CC_OP_SHR8 : CC_OP_SAR8;
    bool live = to_mem || flags_live(c, in);
    int cond = live && !by_cl ? next_cond(c, in) : -1;
    int rd = dest_reg(&in->dst, S_R), cnt = S_B, a;
    if (!live && by_cl && size == 4) {                       // a count of 0 is a plain move
        a = rd; cnt = HOST(R_ECX);
        emit(c, in->op == OP_SHL ? a64_enc_lslv(rd, a, cnt) : in->op == OP_SHR ? a64_enc_lsrv(rd, a, cnt)
                                                            : a64_enc_asrv(rd, a, cnt));
        return ST_NEXT;
    }
    int ea = to_mem ? emit_ea(c, in) : -1;
    fixup_t zero = { 0 };
    if (by_cl) {
        emit(c, a64_enc_ubfx(S_B, HOST(R_ECX), 0, 5));
        zero = branch_fwd(c, a64_enc_cbz_w(S_B, 0));
    }
    if (to_mem) { rmw_read(c, ea, size, S_A); a = S_A; }
    else a = load_op(c, in, &in->dst, ea, S_A);              // zero-extended
    if (a < 0) return ST_FAIL;
    if (live && !by_cl) mov_imm(c, S_B, n);
    if (live && !to_mem) st_srcs(c, a, S_B);
    bool want_cf = cond >= 0 && cond >> 1 == 1 && n <= 8u * (uint32_t)size;   // the last bit shifted out
    if (want_cf) emit(c, a64_enc_ubfx(S_X, a, in->op == OP_SHL ? 8 * size - (int)n : (int)n - 1, 1));
    int src = a;
    if (in->op == OP_SAR && size < 4) {
        emit(c, size == 1 ? a64_enc_sxtb(S_R, a) : a64_enc_sxth(S_R, a));
        src = S_R;
    }
    if (by_cl)
        emit(c, in->op == OP_SHL ? a64_enc_lslv(rd, src, S_B) : in->op == OP_SHR ? a64_enc_lsrv(rd, src, S_B)
                                                               : a64_enc_asrv(rd, src, S_B));
    else
        emit(c, in->op == OP_SHL ? a64_enc_lsl_imm(rd, src, (int)n) : in->op == OP_SHR ? a64_enc_lsr_imm(rd, src, (int)n)
                                                                   : a64_enc_asr_imm(rd, src, (int)n));
    if (size < 4 && in->op != OP_SHR) emit(c, size == 1 ? a64_enc_uxtb(rd, rd) : a64_enc_uxth(rd, rd));
    if (to_mem) {
        tail_cc(rmw_write(c, ea, rd, size, TAIL_CC), fam, size, rd, a, S_B);
        st_srcs(c, a, S_B);
    } else {
        st_reg(c, rd, in->dst.reg, size);
    }
    if (live) {
        c->nz = 0;
        set_cc(c, fam, size, rd);
        if (want_cf) { emit(c, a64_enc_cmp_imm(S_X, 0)); set_nz(c, K_BIT, 2); }
        else nz_from_regs(c, K_SHL, size, -1, -1, rd, cond);
    }
    if (by_cl) { patch_here(c, zero); if (live) c->cc_known = 0; c->nz = 0; }
    return ST_NEXT;
}

// MUL / IMUL r/m32 (EDX:EAX = EAX * r/m) and IMUL r32, r/m32 [, imm]. Flags lazily (CC_OP_MUL32).
static step_t tr_mul(ctx_t *c, const insn_t *in)
{
    bool sgn = in->op == OP_IMUL, live = flags_live(c, in);
    int ea = has_mem(in) ? emit_ea(c, in) : -1, a, b;
    if (in->src.kind == OPK_NONE) {                          // one operand: EDX:EAX
        a = load_op(c, in, &in->dst, ea, S_A);
        if (a < 0) return ST_FAIL;
        emit(c, sgn ? a64_enc_smull(S_R, HOST(R_EAX), a) : a64_enc_umull(S_R, HOST(R_EAX), a));
        emit(c, a64_enc_mov_w(HOST(R_EAX), S_R));
        emit(c, a64_enc_lsr_x_imm(HOST(R_EDX), S_R, 32));
        if (!live) return ST_NEXT;
        if (sgn) emit(c, a64_enc_cmp_x_sxtw(S_R, S_R));
        else     emit(c, a64_enc_cmp_imm(HOST(R_EDX), 0));
    } else {                                                 // IMUL r32, r/m32 [, imm]: truncated
        if (in->src2.kind == OPK_IMM) {
            a = load_op(c, in, &in->src, ea, S_A);
            mov_imm(c, S_B, in->imm);
            b = S_B;
        } else {
            a = HOST(in->dst.reg);
            b = load_op(c, in, &in->src, ea, S_B);
        }
        if (a < 0 || b < 0) return ST_FAIL;
        emit(c, a64_enc_smull(S_R, a, b));
        emit(c, a64_enc_mov_w(HOST(in->dst.reg), S_R));
        if (!live) return ST_NEXT;
        emit(c, a64_enc_cmp_x_sxtw(S_R, S_R));
    }
    emit(c, a64_enc_cset(S_X, A64_NE));
    st_srcs(c, S_X, -1);
    set_cc(c, CC_OP_MUL8, 4, S_R);
    return ST_NEXT;
}

static step_t tr_xchg(ctx_t *c, const insn_t *in)
{
    int ea = has_mem(in) ? emit_ea(c, in) : -1;
    const operand_t *m = in->dst.kind == OPK_MEM ? &in->dst : &in->src, *r = m == &in->dst ? &in->src : &in->dst;
    if (r->kind != OPK_REG) return ST_FAIL;
    if (m->kind == OPK_MEM) {
        rmw_read(c, ea, m->size, S_A);
        int v = load_op(c, in, r, ea, S_B);
        rmw_write(c, ea, v, m->size, TAIL_LATER);
        st_reg(c, S_A, r->reg, r->size);
        return ST_NEXT;
    }
    if (m->kind != OPK_REG) return ST_FAIL;
    ld_reg(c, S_A, m->reg, m->size);
    ld_reg(c, S_B, r->reg, r->size);
    st_reg(c, S_B, m->reg, m->size);
    st_reg(c, S_A, r->reg, r->size);
    return ST_NEXT;
}

static step_t tr_movx(ctx_t *c, const insn_t *in)
{
    int ea = has_mem(in) ? emit_ea(c, in) : -1, rd = dest_reg(&in->dst, S_A), v;
    if (in->op == OP_MOVSX && in->src.kind == OPK_REG && in->src.size == 2) v = HOST(in->src.reg);
    else v = load_op(c, in, &in->src, ea, rd);                // zero-extended by the load
    if (v < 0) return ST_FAIL;
    if (in->op == OP_MOVSX) { emit(c, in->src.size == 1 ? a64_enc_sxtb(rd, v) : a64_enc_sxth(rd, v)); v = rd; }
    return store_op(c, &in->dst, ea, v, TAIL_NONE) ? ST_NEXT : ST_FAIL;
}

static step_t tr_lea(ctx_t *c, const insn_t *in)
{
    if (in->dst.kind != OPK_REG) return ST_FAIL;
    // With base and displacement but no index the result can go straight into the register; an index
    // is read before anything is written, too.
    int rd = dest_reg(&in->dst, S_A);
    emit_off(c, in, rd);
    st_reg(c, rd, in->dst.reg, in->dst.size);
    return ST_NEXT;
}

static step_t tr_push(ctx_t *c, const insn_t *in)
{
    int v;
    if (in->src.kind == OPK_IMM) { mov_imm(c, S_A, in->imm); v = S_A; }
    else v = load_op(c, in, &in->src, has_mem(in) ? emit_ea(c, in) : -1, S_A);   // address uses the old ESP
    if (v < 0) return ST_FAIL;
    push_reg(c, v, in->opsize, TAIL_ESP);
    return ST_NEXT;
}

static step_t tr_pop(ctx_t *c, const insn_t *in)
{
    if (in->dst.kind != OPK_REG && in->dst.kind != OPK_MEM) return ST_FAIL;
    if (in->dst.kind == OPK_REG) {
        int rd = in->dst.reg == R_ESP ? S_A : dest_reg(&in->dst, S_A);
        pop_reg(c, rd, in->opsize);
        st_reg(c, rd, in->dst.reg, in->dst.size);
        return ST_NEXT;
    }
    pop_reg(c, S_A, in->opsize);
    // The address uses the new ESP, but the write can fault: keep the old ESP until it is done.
    int ea = emit_ea(c, in);
    mov(c, S_EA, ea);
    adjust_sp(c, 0u - (uint32_t)in->opsize);
    call_write(c, S_EA, S_A, in->dst.size, TAIL_LATER);
    adjust_sp(c, (uint32_t)in->opsize);
    return ST_NEXT;
}

static uint32_t next_eip(const ctx_t *c, const insn_t *in, uint32_t delta)
{
    uint32_t v = c->eip + in->len + delta;
    return in->opsize == 2 ? (v & 0xFFFF) : v;
}

// S_B = target of an indirect jmp/call.
static bool load_target(ctx_t *c, const insn_t *in)
{
    int v = load_op(c, in, &in->dst, has_mem(in) ? emit_ea(c, in) : -1, S_B);
    if (v < 0) return false;
    mov(c, S_B, v);
    return true;
}

static step_t tr_call(ctx_t *c, const insn_t *in)
{
    uint32_t ret = next_eip(c, in, 0);
    if (in->dst.kind == OPK_REL) {
        mov_imm(c, S_A, ret);
        push_reg(c, S_A, in->opsize, TAIL_IGNORE);
        c->eip = next_eip(c, in, in->imm);
        finish_chain(c, c->eip);
        return ST_END;
    }
    if (!load_target(c, in)) return ST_FAIL;                 // read before the push
    mov_imm(c, S_A, ret);
    push_reg(c, S_A, in->opsize, TAIL_IGNORE);
    finish_dyn(c, S_B);
    return ST_END;
}

static step_t tr_jmp(ctx_t *c, const insn_t *in)
{
    if (in->dst.kind == OPK_REL) {
        c->eip = next_eip(c, in, in->imm);
        finish_chain(c, c->eip);
        return ST_END;
    }
    if (!load_target(c, in)) return ST_FAIL;
    finish_dyn(c, S_B);
    return ST_END;
}

static step_t tr_ret(ctx_t *c, const insn_t *in)
{
    pop_reg(c, S_B, in->opsize);
    if (in->src.kind == OPK_IMM && in->imm) adjust_sp(c, in->imm);
    finish_dyn(c, S_B);
    return ST_END;
}

// ESP = EBP, pop EBP. ESP changes only after the read, which can fault.
static step_t tr_leave(ctx_t *c, const insn_t *in)
{
    ld_reg(c, S_X, R_EBP, c->ss32 ? 4 : 2);
    call_read(c, stack_ea(c), in->opsize, S_A);
    emit(c, a64_enc_add_imm(S_X, S_X, in->opsize));
    st_reg(c, S_X, R_ESP, c->ss32 ? 4 : 2);
    st_reg(c, S_A, R_EBP, in->opsize);
    return ST_NEXT;
}

// Set or clear a bit in eflags (IF, DF).
static step_t tr_flagbit(ctx_t *c, uint32_t mask, bool set)
{
    ld(c, T0, OFF_EFLAGS);
    mov_imm(c, T1, mask);
    emit(c, a64_enc_alu(set ? A64_OP_ORR : A64_OP_BIC, T0, T0, T1));
    st(c, T0, OFF_EFLAGS);
    return ST_NEXT;
}

// CLC / STC / CMC: materialize the lazy flags, then edit CF.
static step_t tr_carry(ctx_t *c, uint32_t opbase)
{
    c->cc_known = 0;
    call(c, (const void *)cpu_flush_flags);
    ld(c, T0, OFF_EFLAGS);
    mov_imm(c, T1, EFL_CF);
    emit(c, a64_enc_alu(opbase, T0, T0, T1));
    st(c, T0, OFF_EFLAGS);
    return ST_NEXT;
}

/* ---- branches ---- */

// The taken side leaves the block (code behind it); the block goes on with the next instruction.
#define MAX_SIDE_EXITS 8
static step_t tr_jcc(ctx_t *c, const insn_t *in)
{
    uint32_t taken = next_eip(c, in, in->imm), fall = seq_eip(c, in);
    int arm = emit_cond(c, in->cond);
    fixup_t f = branch_fwd(c, a64_enc_bcond(arm, 0));
    cold_t *k = cold_new(c, COLD_CHAIN);
    k->site[k->n++] = f;
    k->next = taken;
    k->sti = c->sti;
    c->dyn_exit = true;
    if (c->j->superblocks && !c->j->single_step && !c->sti && ++c->side_exits < MAX_SIDE_EXITS) return ST_NEXT;
    finish_chain(c, fall);
    c->eip = fall;
    return ST_END;
}

// LOOP / LOOPE / LOOPNE / JCXZ. The counter is CX or ECX by address size.
static step_t tr_loop(ctx_t *c, const insn_t *in)
{
    int asz = in->addrsize;
    uint32_t taken = next_eip(c, in, in->imm), fall = seq_eip(c, in);
    fixup_t nt[2];
    int n = 0;
    if (in->op == OP_JCXZ) {
        ld_reg(c, S_A, R_ECX, asz);
        nt[n++] = branch_fwd(c, a64_enc_cbnz_w(S_A, 0));
    } else {
        emit(c, a64_enc_sub_imm(S_A, HOST(R_ECX), 1));
        st_reg(c, S_A, R_ECX, asz);
        if (asz == 2) emit(c, a64_enc_uxth(S_A, S_A));
        nt[n++] = branch_fwd(c, a64_enc_cbz_w(S_A, 0));
        if (in->op != OP_LOOP) nt[n++] = branch_fwd(c, a64_enc_bcond(emit_cond(c, in->op == OP_LOOPE ? 4 : 5) ^ 1, 0));
    }
    finish_chain(c, taken);
    for (int i = 0; i < n; i++) patch_here(c, nt[i]);
    finish_chain(c, fall);
    c->eip = fall;
    c->dyn_exit = true;
    return ST_END;
}

static step_t tr_setcc(ctx_t *c, const insn_t *in)
{
    int ea = has_mem(in) ? emit_ea(c, in) : -1;
    emit(c, a64_enc_cset(S_A, emit_cond(c, in->cond)));
    return store_op(c, &in->dst, ea, S_A, TAIL_NONE) ? ST_NEXT : ST_FAIL;
}

// The source is always read (memory operands can fault even when the condition is false).
static step_t tr_cmov(ctx_t *c, const insn_t *in)
{
    if (in->dst.kind != OPK_REG) return ST_FAIL;
    int b = load_op(c, in, &in->src, has_mem(in) ? emit_ea(c, in) : -1, S_B);
    if (b < 0) return ST_FAIL;
    int arm = emit_cond(c, in->cond);
    int rd = dest_reg(&in->dst, S_R);
    emit(c, a64_enc_csel(rd, b, HOST(in->dst.reg), arm));
    st_reg(c, rd, in->dst.reg, in->dst.size);
    return ST_NEXT;
}

/* ---- generic C helper ---- */

static const jit_hrec_t *new_rec(ctx_t *c, const insn_t *in)
{
    jit_hrec_t *r = arena_alloc(c->j);
    if (!r) return NULL;
    r->in = *in;
    r->eip = c->eip;
    r->next_eip = seq_eip(c, in);
    return r;
}

static void call_helper(ctx_t *c, const jit_hrec_t *r)
{
    a64_mov_imm64(&c->e, 1, (uint64_t)(uintptr_t)r);
    bl_to(c, c->j->stub_helper);
}

// Call helper_exec with a saved copy of the instruction. A nonzero result ends
// the block with that exit code (helper_exec has set cpu->eip).
static step_t tr_helper(ctx_t *c, const insn_t *in, bool ends)
{
    if (in->op != OP_SIMD || (in->opcode & 0xFF) == 0x77 || (in->opcode & 0xFF) == 0xAE) c->simd = 0;
    const jit_hrec_t *r = new_rec(c, in);
    if (!r) return ST_FAIL;
    call_helper(c, r);
    if (ends) {
        branch_to(c, a64_enc_b(0), c->j->exit_stub);
        c->exit = in->op == OP_HLT ? JIT_EXIT_HALT : JIT_EXIT_OK;   // nominal: the helper decides
        c->dyn_exit = true;
        return ST_END;
    }
    fixup_t f = branch_fwd(c, a64_enc_cbnz_w(0, 0));
    cold_t *k = cold_new(c, COLD_RET);
    k->site[k->n++] = f;
    if (c->flat && (((in->op == OP_MOV || in->op == OP_POP) && in->dst.kind == OPK_SEG) || in->op == OP_LES || in->op == OP_LDS)) {
        // DS or ES changed: the rest of the block assumes base 0.
        ld(c, T0, OFF_SEG_BASE(S_DS));
        ld(c, T1, OFF_SEG_BASE(S_ES));
        emit(c, a64_enc_alu(A64_OP_ORR, T0, T0, T1));
        f = branch_fwd(c, a64_enc_cbnz_w(T0, 0));
        k = cold_new(c, COLD_EXIT);
        k->site[k->n++] = f;
        k->next = seq_eip(c, in);
    }
    return ST_NEXT;
}

/* ---- x87 data moves as ARM64 code ----
 * FXCH, FLD ST(i), FST(P) ST(i), FLD m32/m64, FST(P) m32 (round to nearest), FLDCW, FNSTCW.
 * Each first checks everything that could make the instruction do anything but the plain move
 * (pending #MF, CR0.EM/TS, empty or full registers, NaN/infinity/denormal values, fast-TLB miss,
 * results out of range, for FST m32 PE unmasked or RC other than nearest) and branches to the
 * C path (fpu_jit_mem/reg, then helper_exec) on any of them before changing anything. Results,
 * tags (recomputed from the values like set_preg's tag_of), status (TOP, C1, PE) and the FPU
 * pointer registers are those of fpu.c's general code; test_x87 compares the two.
 * Registers: w1 = status word, w2 = tag word, w3 = TOP, w0/w4..w8/w13..w15 and T0/T1 scratch;
 * the memory forms keep the linear address in S_A and x11 = fast-TLB addend after the lookup. */
enum { X_SW = 1, X_TW = 2, X_TOP = 3 };
#define X87_MAX_SLOW 24

typedef struct slowlist { fixup_t f[X87_MAX_SLOW]; int n; } slowlist_t;

static void x_slow(ctx_t *c, slowlist_t *sl, uint32_t word)
{
    if (sl->n < X87_MAX_SLOW) sl->f[sl->n++] = branch_fwd(c, word);
    else c->e.overflow = true;                               // cannot happen; discard the block
}

static void x_slow_add(ctx_t *c, slowlist_t *sl, const fixup_t *f, int n)   // already-emitted branches
{
    for (int k = 0; k < n; k++) {
        if (sl->n < X87_MAX_SLOW) sl->f[sl->n++] = f[k];
        else c->e.overflow = true;
    }
}

// Status/CR0 checks; loads w1 (and w2, w3 unless control). pm: PE must be masked (the form can
// be inexact); pc64: precision control must be 64 bits (native arithmetic).
static void x_guard(ctx_t *c, slowlist_t *sl, bool control, bool pm, bool pc64)
{
    emit(c, a64_enc_ldrh(X_SW, R_CPU, OFF_FPU_SW));
    if (!control) {
        emit(c, a64_enc_ubfx(T0, X_SW, 7, 1));               // ES: #MF pending
        x_slow(c, sl, a64_enc_cbnz_w(T0, 0));
    }
    ld(c, T0, OFF_CR0);
    emit(c, a64_enc_ubfx(T0, T0, 2, 2));                     // EM, TS: #NM
    x_slow(c, sl, a64_enc_cbnz_w(T0, 0));
    if (pm || pc64) emit(c, a64_enc_ldrh(T0, R_CPU, OFF_FPU_CW));
    if (pm) {
        emit(c, a64_enc_ubfx(T1, T0, 5, 1));                 // PM masked
        x_slow(c, sl, a64_enc_cbz_w(T1, 0));
    }
    if (pc64) {
        emit(c, a64_enc_ubfx(T1, T0, 8, 2));                 // PC = 3
        emit(c, a64_enc_cmp_imm(T1, 3));
        x_slow(c, sl, a64_enc_bcond(A64_NE, 0));
    }
    if (!control) {
        emit(c, a64_enc_ldrh(X_TW, R_CPU, OFF_FPU_TW));
        emit(c, a64_enc_ubfx(X_TOP, X_SW, 11, 3));
    }
}

static void x_phys(ctx_t *c, int rd, int i)                  // rd = (TOP + i) & 7
{
    emit(c, a64_enc_add_imm(rd, X_TOP, (uint32_t)i & 7));
    emit(c, a64_enc_ubfx(rd, rd, 0, 3));
}

static void x_tag(ctx_t *c, int rd, int p)                   // rd = tag of physical register p
{
    emit(c, a64_enc_alu(A64_OP_ADD, rd, p, p));
    emit(c, a64_enc_lsrv(rd, X_TW, rd));
    emit(c, a64_enc_ubfx(rd, rd, 0, 2));
}

// Branch to the slow path unless physical register p is empty (want_empty) / present.
static void x_need(ctx_t *c, slowlist_t *sl, int p, bool want_empty)
{
    x_tag(c, T0, p);
    emit(c, a64_enc_cmp_imm(T0, 3));
    x_slow(c, sl, a64_enc_bcond(want_empty ? A64_NE : A64_EQ, 0));
}

static void x_off(ctx_t *c, int rd, int p)                   // rd = offsetof(st[p])
{
    emit(c, a64_enc_alu_lsl(A64_OP_ADD, rd, p, p, 2));
    emit(c, a64_enc_lsl_imm(rd, rd, 1));
    emit(c, a64_enc_add_imm(rd, rd, OFF_ST));
}

static void x_load(ctx_t *c, int xs, int we, int off)        // xs = significand, we = sign/exponent
{
    emit(c, a64_enc_ldr_uxtw(8, xs, R_CPU, off));
    emit(c, a64_enc_add_imm(T0, off, 8));
    emit(c, a64_enc_ldr_uxtw(2, we, R_CPU, T0));
}

static void x_store(ctx_t *c, int xs, int we, int off)
{
    emit(c, a64_enc_str_uxtw(8, xs, R_CPU, off));
    emit(c, a64_enc_add_imm(T0, off, 8));
    emit(c, a64_enc_str_uxtw(2, we, R_CPU, T0));
}

// rd = tag_of(value): 0 valid, 1 zero, 2 special. Uses T0.
static void x_tag_of(ctx_t *c, int rd, int we, int xs)
{
    emit(c, a64_enc_movz(rd, 2, 0));
    emit(c, a64_enc_ubfx(T0, we, 0, 15));
    fixup_t zero = branch_fwd(c, a64_enc_cbz_w(T0, 0));
    emit(c, a64_enc_add_imm(T0, T0, 1));
    emit(c, a64_enc_ubfx(T0, T0, 15, 1));
    fixup_t d1 = branch_fwd(c, a64_enc_cbnz_w(T0, 0));       // exponent 0x7FFF
    emit(c, a64_enc_lsr_x_imm(T0, xs, 63));
    fixup_t d2 = branch_fwd(c, a64_enc_cbz_w(T0, 0));        // no integer bit: unsupported
    emit(c, a64_enc_movz(rd, 0, 0));
    fixup_t d3 = branch_fwd(c, a64_enc_b(0));
    patch_here(c, zero);
    fixup_t d4 = branch_fwd(c, a64_enc_cbnz_x(xs, 0));       // denormal
    emit(c, a64_enc_movz(rd, 1, 0));
    patch_here(c, d1); patch_here(c, d2); patch_b_here(c, d3); patch_here(c, d4);
}

static void x_set_tag(ctx_t *c, int p, int tag)              // tag word field p = tag (T0, T1)
{
    emit(c, a64_enc_alu(A64_OP_ADD, T0, p, p));
    emit(c, a64_enc_movz(T1, 3, 0));
    emit(c, a64_enc_lslv(T1, T1, T0));
    emit(c, a64_enc_alu(A64_OP_BIC, X_TW, X_TW, T1));
    emit(c, a64_enc_lslv(T1, tag, T0));
    emit(c, a64_enc_alu(A64_OP_ORR, X_TW, X_TW, T1));
}

static void x_set_top(ctx_t *c, int t)
{
    emit(c, a64_enc_movz(T0, 0x3800, 0));
    emit(c, a64_enc_alu(A64_OP_BIC, X_SW, X_SW, T0));
    emit(c, a64_enc_alu_lsl(A64_OP_ORR, X_SW, X_SW, t, 11));
}

static void x_pop(ctx_t *c)                                  // tag(TOP) = empty, TOP + 1
{
    emit(c, a64_enc_movz(0, 3, 0));
    x_set_tag(c, X_TOP, 0);
    x_phys(c, 4, 1);
    x_set_top(c, 4);
}

// Last-instruction pointers (non-control instructions), then write back status and tags.
static void x_finish(ctx_t *c, const insn_t *in, uint32_t op)
{
    mov_imm(c, T0, c->eip);
    st(c, T0, OFF_FPU_IP);
    emit(c, a64_enc_ldrh(T0, R_CPU, OFF_SEG_SEL(S_CS)));
    emit(c, a64_enc_strh(T0, R_CPU, OFF_FPU_CS));
    emit(c, a64_enc_movz(T0, (uint16_t)op, 0));
    emit(c, a64_enc_strh(T0, R_CPU, OFF_FPU_OP));
    if (in->mod != 3) {
        st(c, S_EA, OFF_FPU_DP);
        emit(c, a64_enc_ldrh(T0, R_CPU, OFF_SEG_SEL(in->mem.seg)));
        emit(c, a64_enc_strh(T0, R_CPU, OFF_FPU_DS));
    }
    emit(c, a64_enc_strh(X_SW, R_CPU, OFF_FPU_SW));
    emit(c, a64_enc_strh(X_TW, R_CPU, OFF_FPU_TW));
}

#define X64(w) ((w) | A64_X)

// Rounding decision (fpu.c's round_up): `rest` (X) is the discarded part with one half = 2^63,
// odd the kept part's low bit, sign the value's sign, rc the RC field. Sets up and inexact (0/1).
// Uses T0, T1; up, inexact must differ from the inputs.
static void x_round_up(ctx_t *c, int up, int inexact, int rest, int odd, int sign, int rc)
{
    emit(c, a64_enc_cmp_x(rest, A64_ZR));
    emit(c, a64_enc_cset(inexact, A64_NE));
    emit(c, a64_enc_movz_x(T1, 0x8000, 3));
    emit(c, a64_enc_cmp_x(rest, T1));
    emit(c, a64_enc_cset(up, A64_HI));                       // nearest: above one half,
    emit(c, a64_enc_csel(up, odd, up, A64_EQ));              // or exactly half and odd
    emit(c, a64_enc_movz(T0, 1, 0));
    emit(c, a64_enc_alu(A64_OP_EOR, T0, T0, sign));
    emit(c, a64_enc_cmp_imm(rc, 1));
    emit(c, a64_enc_csel(T0, sign, T0, A64_EQ));             // down: negative; up: positive
    emit(c, a64_enc_alu(A64_OP_AND, T0, T0, inexact));
    emit(c, a64_enc_cmp_imm(rc, 0));
    emit(c, a64_enc_csel(up, up, T0, A64_EQ));
    emit(c, a64_enc_cmp_imm(rc, 3));
    emit(c, a64_enc_csel(up, A64_ZR, up, A64_EQ));           // chop
}

// Slow path unless (sig X, se W) is ordinary: zero or a normal number (not a denormal, NaN,
// infinity or unsupported encoding).
static void x_need_ordinary(ctx_t *c, slowlist_t *sl, int sig, int se)
{
    emit(c, a64_enc_ubfx(T0, se, 0, 15));
    fixup_t nz = branch_fwd(c, a64_enc_cbnz_w(T0, 0));
    x_slow(c, sl, a64_enc_cbnz_x(sig, 0));                   // denormal
    fixup_t ok = branch_fwd(c, a64_enc_b(0));
    patch_here(c, nz);
    emit(c, a64_enc_add_imm(T0, T0, 1));
    emit(c, a64_enc_ubfx(T0, T0, 15, 1));
    x_slow(c, sl, a64_enc_cbnz_w(T0, 0));
    emit(c, a64_enc_lsr_x_imm(T0, sig, 63));
    x_slow(c, sl, a64_enc_cbz_w(T0, 0));
    patch_b_here(c, ok);
}

// (sig, se) = the float32/float64 at [x11 + S_A], which must be zero or normal. Uses x5, T0, T1.
static void x_load_real_ordinary(ctx_t *c, slowlist_t *sl, int size, int sig, int se)
{
    fixup_t zero;
    if (size == 4) {
        emit(c, a64_enc_ldr_uxtw(4, 5, 11, S_A));
        emit(c, a64_enc_ubfx(T0, 5, 23, 8));
        emit(c, a64_enc_lsr_imm(T1, 5, 31));
        zero = branch_fwd(c, a64_enc_cbz_w(T0, 0));
        emit(c, a64_enc_cmp_imm(T0, 0xFF));
        x_slow(c, sl, a64_enc_bcond(A64_EQ, 0));
        emit(c, a64_enc_lsl_x_imm(sig, 5, 40));
        emit(c, a64_enc_movz(5, 16383 - 127, 0));
    } else {
        emit(c, a64_enc_ldr_uxtw(8, 5, 11, S_A));
        emit(c, a64_enc_ubfx_x(T0, 5, 52, 11));
        emit(c, a64_enc_lsr_x_imm(T1, 5, 63));
        zero = branch_fwd(c, a64_enc_cbz_w(T0, 0));
        emit(c, a64_enc_cmp_imm(T0, 0x7FF));
        x_slow(c, sl, a64_enc_bcond(A64_EQ, 0));
        emit(c, a64_enc_lsl_x_imm(sig, 5, 11));
        emit(c, a64_enc_movz(5, 16383 - 1023, 0));
    }
    emit(c, a64_enc_alu(A64_OP_ADD, T0, T0, 5));
    emit(c, a64_enc_alu_lsl(A64_OP_ORR, se, T0, T1, 15));
    emit(c, a64_enc_movz_x(T0, 0x8000, 3));
    emit(c, a64_enc_orr_x(sig, sig, T0));
    fixup_t done = branch_fwd(c, a64_enc_b(0));
    patch_here(c, zero);                                     // exponent 0: zero, or a denormal (slow)
    if (size == 4) emit(c, a64_enc_lsl_imm(T0, 5, 9)); else emit(c, a64_enc_lsl_x_imm(T0, 5, 12));
    x_slow(c, sl, size == 4 ? a64_enc_cbnz_w(T0, 0) : a64_enc_cbnz_x(T0, 0));
    emit(c, a64_enc_movz_x(sig, 0, 0));
    emit(c, a64_enc_lsl_imm(se, T1, 15));
    patch_b_here(c, done);
}

/* Exact FADD/FSUB/FSUBR/FMUL of two normal operands at PC = 64 bits, any RC: fpu.c's native_arith
 * in ARM64. Operand a = (x6, w7), b = (x8, w13); aop 0 add, 1 mul, 4 a - b (SUBR is loaded
 * swapped). Result: sign w15, exponent w14, significand x16, discarded part x17 (half = 2^63),
 * then rounded, range-checked (slow path outside the normal range); rounded up w13, inexact w8.
 * Uses w0, w5, T0, T1 and the operands' registers. */
static void x_exact_ret(ctx_t *c)                            // not rounded, exact
{
    emit(c, a64_enc_movz(13, 0, 0));
    emit(c, a64_enc_movz(8, 0, 0));
    emit(c, A64_RET);
}

static void x_arith_compute(ctx_t *c, slowlist_t *sl, int aop)
{
    // Zero operands (the callers let only zeros and normal numbers through): exact results.
    if (aop == 4) {                                          // a - b = a + (-b)
        emit(c, a64_enc_movz(T0, 0x8000, 0));
        emit(c, a64_enc_alu(A64_OP_EOR, 13, 13, T0));
    }
    emit(c, a64_enc_ubfx(T0, 7, 0, 15));
    fixup_t az = branch_fwd(c, a64_enc_cbz_w(T0, 0));
    emit(c, a64_enc_ubfx(T0, 13, 0, 15));
    fixup_t bz = branch_fwd(c, a64_enc_cbz_w(T0, 0));
    fixup_t go = branch_fwd(c, a64_enc_b(0));
    patch_here(c, az);
    patch_here(c, bz);
    emit(c, a64_enc_movz(0, 0, 0));
    emit(c, a64_enc_movz_x(16, 0, 0));
    if (aop == 1) {                                          // x * 0 = 0 with the sign of the product
        emit(c, a64_enc_alu(A64_OP_EOR, 7, 7, 13));
        emit(c, a64_enc_movz(T0, 0x8000, 0));
        emit(c, a64_enc_alu(A64_OP_AND, 7, 7, T0));
        x_exact_ret(c);
    } else {
        // x + 0 = x; 0 + y = y; 0 + 0: equal signs keep it, else -0 when rounding down, +0 otherwise
        emit(c, a64_enc_ubfx(T0, 13, 0, 15));
        fixup_t b_nz = branch_fwd(c, a64_enc_cbnz_w(T0, 0));  // a is zero: the result is b
        emit(c, a64_enc_ubfx(T0, 7, 0, 15));
        fixup_t a_nz = branch_fwd(c, a64_enc_cbnz_w(T0, 0));  // b is zero: the result is a
        emit(c, a64_enc_alu(A64_OP_EOR, T0, 7, 13));
        emit(c, a64_enc_ubfx(T0, T0, 15, 1));
        fixup_t same = branch_fwd(c, a64_enc_cbz_w(T0, 0));
        emit(c, a64_enc_ldrh(T0, R_CPU, OFF_FPU_CW));
        emit(c, a64_enc_ubfx(T0, T0, 10, 2));
        emit(c, a64_enc_cmp_imm(T0, 1));
        emit(c, a64_enc_movz(7, 0x8000, 0));
        emit(c, a64_enc_csel(7, 7, A64_ZR, A64_EQ));
        patch_here(c, same);
        x_exact_ret(c);
        patch_here(c, b_nz);
        emit(c, a64_enc_mov_w(7, 13));
        emit(c, a64_enc_mov_x(16, 8));
        x_exact_ret(c);
        patch_here(c, a_nz);
        emit(c, a64_enc_mov_x(16, 6));
        x_exact_ret(c);
    }
    patch_b_here(c, go);
    if (aop == 1) {
        emit(c, a64_enc_alu(A64_OP_EOR, 15, 7, 13));
        emit(c, a64_enc_ubfx(15, 15, 15, 1));
        emit(c, a64_enc_ubfx(14, 7, 0, 15));
        emit(c, a64_enc_ubfx(T0, 13, 0, 15));
        emit(c, a64_enc_alu(A64_OP_ADD, 14, 14, T0));
        mov_imm(c, T0, 16382);
        emit(c, a64_enc_alu(A64_OP_SUB, 14, 14, T0));        // exponent if the product has bit 127
        emit(c, a64_enc_mul_x(17, 6, 8));
        emit(c, a64_enc_umulh(16, 6, 8));
        emit(c, a64_enc_lsr_x_imm(T0, 16, 63));
        fixup_t top = branch_fwd(c, a64_enc_cbnz_w(T0, 0));
        emit(c, a64_enc_lsl_x_imm(16, 16, 1));
        emit(c, X64(a64_enc_alu_lsr(A64_OP_ORR, 16, 16, 17, 63)));
        emit(c, a64_enc_lsl_x_imm(17, 17, 1));
        emit(c, a64_enc_sub_imm(14, 14, 1));
        patch_here(c, top);
    } else {
        emit(c, a64_enc_ubfx(14, 7, 0, 15));
        emit(c, a64_enc_ubfx(5, 13, 0, 15));
        // a = the larger magnitude
        emit(c, a64_enc_cmp_w(14, 5));
        fixup_t keep1 = branch_fwd(c, a64_enc_bcond(A64_HI, 0));
        fixup_t swap1 = branch_fwd(c, a64_enc_bcond(A64_LO, 0));
        emit(c, a64_enc_cmp_x(6, 8));
        fixup_t keep2 = branch_fwd(c, a64_enc_bcond(A64_HS, 0));
        patch_here(c, swap1);
        emit(c, a64_enc_mov_x(T0, 6)); emit(c, a64_enc_mov_x(6, 8)); emit(c, a64_enc_mov_x(8, T0));
        emit(c, a64_enc_mov_w(T0, 7)); emit(c, a64_enc_mov_w(7, 13)); emit(c, a64_enc_mov_w(13, T0));
        emit(c, a64_enc_mov_w(T0, 14)); emit(c, a64_enc_mov_w(14, 5)); emit(c, a64_enc_mov_w(5, T0));
        patch_here(c, keep1); patch_here(c, keep2);
        emit(c, a64_enc_lsr_imm(15, 7, 15));                 // sign of the result
        // b's significand aligned to a's: hi x16 : lo x17, sticky w0
        emit(c, a64_enc_alu(A64_OP_SUB, 5, 14, 5));         // d
        emit(c, a64_enc_movz_x(17, 0, 0));
        emit(c, a64_enc_movz(0, 0, 0));
        emit(c, a64_enc_mov_x(16, 8));
        fixup_t al0 = branch_fwd(c, a64_enc_cbz_w(5, 0));
        emit(c, a64_enc_cmp_imm(5, 64));
        fixup_t big = branch_fwd(c, a64_enc_bcond(A64_HS, 0));
        emit(c, a64_enc_movz(T0, 64, 0));
        emit(c, a64_enc_alu(A64_OP_SUB, T0, T0, 5));
        emit(c, X64(a64_enc_lslv(17, 8, T0)));
        emit(c, X64(a64_enc_lsrv(16, 8, 5)));
        fixup_t al1 = branch_fwd(c, a64_enc_b(0));
        patch_here(c, big);
        emit(c, a64_enc_cmp_imm(5, 128));
        fixup_t huge = branch_fwd(c, a64_enc_bcond(A64_HS, 0));
        emit(c, X64(a64_enc_lsrv(17, 8, 5)));               // shift d - 64 (count mod 64)
        emit(c, a64_enc_alu(A64_OP_SUB, T0, A64_ZR, 5));
        emit(c, X64(a64_enc_lslv(T0, 8, T0)));               // bits shifted out (128 - d mod 64)
        emit(c, a64_enc_cmp_imm(5, 64));
        emit(c, X64(a64_enc_csel(T0, A64_ZR, T0, A64_EQ)));  // none when d = 64
        emit(c, a64_enc_cmp_x(T0, A64_ZR));
        emit(c, a64_enc_cset(0, A64_NE));
        emit(c, a64_enc_movz_x(16, 0, 0));
        fixup_t al2 = branch_fwd(c, a64_enc_b(0));
        patch_here(c, huge);
        emit(c, a64_enc_movz_x(16, 0, 0));
        emit(c, a64_enc_movz_x(17, 0, 0));
        emit(c, a64_enc_movz(0, 1, 0));
        patch_here(c, al0); patch_b_here(c, al1); patch_b_here(c, al2);
        emit(c, a64_enc_alu(A64_OP_EOR, T0, 7, 13));
        emit(c, a64_enc_ubfx(T0, T0, 15, 1));
        fixup_t diff = branch_fwd(c, a64_enc_cbnz_w(T0, 0));
        emit(c, X64(a64_enc_alu(A64_OP_ADDS, 16, 6, 16)));   // same signs: add
        fixup_t done1 = branch_fwd(c, a64_enc_bcond(A64_LO, 0));
        emit(c, a64_enc_movz(T1, 1, 0));
        emit(c, a64_enc_alu(A64_OP_AND, T0, 17, T1));
        emit(c, a64_enc_alu(A64_OP_ORR, 0, 0, T0));
        emit(c, a64_enc_lsr_x_imm(17, 17, 1));
        emit(c, X64(a64_enc_alu_lsl(A64_OP_ORR, 17, 17, 16, 63)));
        emit(c, a64_enc_lsr_x_imm(16, 16, 1));
        emit(c, a64_enc_movz_x(T0, 0x8000, 3));
        emit(c, a64_enc_orr_x(16, 16, T0));
        emit(c, a64_enc_add_imm(14, 14, 1));
        fixup_t done2 = branch_fwd(c, a64_enc_b(0));
        patch_here(c, diff);                                 // different signs: a - b - sticky
        emit(c, X64(a64_enc_alu(A64_OP_ADD, T0, 17, 0)));
        emit(c, X64(a64_enc_alu(A64_OP_SUBS, 17, A64_ZR, T0)));
        emit(c, X64(a64_enc_alu(A64_OP_SBC, 16, 6, 16)));
        emit(c, a64_enc_orr_x(T0, 16, 17));
        x_slow(c, sl, a64_enc_cbz_x(T0, 0));                 // exactly zero: SoftFloat's sign rules
        fixup_t nz = branch_fwd(c, a64_enc_cbnz_x(16, 0));
        emit(c, a64_enc_mov_x(16, 17));
        emit(c, a64_enc_movz_x(17, 0, 0));
        emit(c, a64_enc_sub_imm(14, 14, 64));
        patch_here(c, nz);
        emit(c, a64_enc_clz_x(T0, 16));
        fixup_t done3 = branch_fwd(c, a64_enc_cbz_w(T0, 0));
        emit(c, X64(a64_enc_lslv(16, 16, T0)));
        emit(c, a64_enc_movz(T1, 64, 0));
        emit(c, a64_enc_alu(A64_OP_SUB, T1, T1, T0));
        emit(c, X64(a64_enc_lsrv(T1, 17, T1)));
        emit(c, a64_enc_orr_x(16, 16, T1));
        emit(c, X64(a64_enc_lslv(17, 17, T0)));
        emit(c, a64_enc_alu(A64_OP_SUB, 14, 14, T0));
        patch_here(c, done1); patch_b_here(c, done2); patch_here(c, done3);
        emit(c, a64_enc_orr_x(17, 17, 0));                   // the sticky bit joins the rest
    }
    emit(c, a64_enc_movz(T1, 1, 0));
    emit(c, a64_enc_alu(A64_OP_AND, 5, 16, T1));             // odd
    emit(c, a64_enc_ldrh(6, R_CPU, OFF_FPU_CW));
    emit(c, a64_enc_ubfx(6, 6, 10, 2));
    x_round_up(c, 13, 8, 17, 5, 15, 6);
    emit(c, X64(a64_enc_alu(A64_OP_ADD, 16, 16, 13)));
    fixup_t nc = branch_fwd(c, a64_enc_cbnz_x(16, 0));
    emit(c, a64_enc_movz_x(16, 0x8000, 3));
    emit(c, a64_enc_add_imm(14, 14, 1));
    patch_here(c, nc);
    emit(c, a64_enc_sub_imm(T0, 14, 1));
    mov_imm(c, T1, 0x7FFD);
    emit(c, a64_enc_cmp_w(T0, T1));
    x_slow(c, sl, a64_enc_bcond(A64_HI, 0));                 // overflow / underflow: general code
    emit(c, a64_enc_alu_lsl(A64_OP_ORR, 7, 14, 15, 15));
}

// The computation lives in one shared routine per operation (emitted next to the exit stub,
// kept across flushes): inline, it made x87-heavy blocks several times larger and the teapot
// slower than the C call (instruction cache). It returns w0 = 0 with the result in x16/w7,
// up w13, inexact w8, or w0 = 1 (slow path, nothing changed).
static void x_arith(ctx_t *c, slowlist_t *sl, int aop, int dst)
{
    uint32_t *core = c->j->x87_core[aop == 0 ? 0 : aop == 1 ? 1 : 2];
    emit(c, a64_enc_bl((int32_t)(core - c->e.p)));
    x_slow(c, sl, a64_enc_cbnz_w(0, 0));
    x_off(c, 5, dst);
    x_store(c, 16, 7, 5);
    emit(c, a64_enc_ubfx(6, 7, 0, 15));
    emit(c, a64_enc_cmp_imm(6, 0));
    emit(c, a64_enc_cset(6, A64_EQ));                        // zero or valid
    x_set_tag(c, dst, 6);
    emit(c, a64_enc_movz(T0, 0x200, 0));
    emit(c, a64_enc_alu(A64_OP_BIC, X_SW, X_SW, T0));
    emit(c, a64_enc_alu_lsl(A64_OP_ORR, X_SW, X_SW, 8, 5));  // PE
    emit(c, a64_enc_alu_lsl(A64_OP_ORR, X_SW, X_SW, 13, 9));  // C1 = rounded up
}

// Emit the inline form if there is one (true); its slow-path branches go into sl.
static bool x87_inline(ctx_t *c, const insn_t *in, uint32_t op, slowlist_t *sl)
{
    int esc = in->opcode & 7, reg = in->reg, i = in->rm;
    if (in->mod == 3) {
        if (esc == 1 && reg == 1) {                          // FXCH ST(i)
            x_guard(c, sl, false, false, false);
            x_phys(c, 4, i);
            x_need(c, sl, X_TOP, false);
            x_need(c, sl, 4, false);
            x_off(c, 5, X_TOP); x_off(c, 6, 4);
            x_load(c, 7, 8, 5); x_load(c, 13, 14, 6);
            x_store(c, 13, 14, 5); x_store(c, 7, 8, 6);
            x_tag_of(c, 0, 14, 13); x_set_tag(c, X_TOP, 0);
            x_tag_of(c, 0, 8, 7);   x_set_tag(c, 4, 0);
            emit(c, a64_enc_movz(T0, 0x200, 0));             // C1 = 0
            emit(c, a64_enc_alu(A64_OP_BIC, X_SW, X_SW, T0));
            x_finish(c, in, op);
            return true;
        }
        if (esc == 1 && reg == 0) {                          // FLD ST(i)
            x_guard(c, sl, false, false, false);
            x_phys(c, 4, i);
            x_phys(c, 6, 7);                                 // the new TOP
            x_need(c, sl, 4, false);
            x_need(c, sl, 6, true);
            x_off(c, 5, 4); x_load(c, 7, 8, 5);
            x_off(c, 5, 6); x_store(c, 7, 8, 5);
            x_tag_of(c, 0, 8, 7); x_set_tag(c, 6, 0);
            x_set_top(c, 6);
            x_finish(c, in, op);
            return true;
        }
        if (((esc == 5 || esc == 7) && (reg == 2 || reg == 3)) || (esc == 1 && reg == 3)) {   // FST(P) ST(i)
            x_guard(c, sl, false, false, false);
            x_need(c, sl, X_TOP, false);
            x_phys(c, 4, i);
            x_off(c, 5, X_TOP); x_load(c, 7, 8, 5);
            x_off(c, 6, 4); x_store(c, 7, 8, 6);
            x_tag_of(c, 0, 8, 7); x_set_tag(c, 4, 0);
            if (!(esc == 5 && reg == 2)) x_pop(c);
            x_finish(c, in, op);
            return true;
        }
        if ((esc == 0 || esc == 4 || esc == 6) && (reg == 0 || reg == 1 || reg == 4 || reg == 5)) {
            // D8: ST0 = ST0 op ST(i). DC/DE: ST(i) = ST(i) op ST0 with SUB/SUBR exchanged
            // (fast_reg's REV table), DE pops.
            int aop = reg;
            bool to_i = esc != 0;
            if (to_i && reg >= 4) aop = reg ^ 1;
            x_guard(c, sl, false, true, true);
            x_phys(c, 4, i);
            x_need(c, sl, X_TOP, false);
            x_need(c, sl, 4, false);
            int pa = to_i ? 4 : X_TOP, pb = to_i ? X_TOP : 4;
            if (aop == 5) { int t = pa; pa = pb; pb = t; aop = 4; }        // b - a
            x_off(c, 5, pa); x_load(c, 6, 7, 5);
            x_off(c, 5, pb); x_load(c, 8, 13, 5);
            x_need_ordinary(c, sl, 6, 7);
            x_need_ordinary(c, sl, 8, 13);
            x_arith(c, sl, aop, to_i ? 4 : X_TOP);
            if (esc == 6) x_pop(c);
            x_finish(c, in, op);
            return true;
        }
        return false;
    }
    bool fld = (esc == 1 || esc == 5) && reg == 0, fst = (esc == 1 || esc == 5) && (reg == 2 || reg == 3);
    bool ldcw = esc == 1 && reg == 5, stcw = esc == 1 && reg == 7;
    bool fist = (esc == 3 || esc == 7) && (reg == 2 || reg == 3);           // FIST(P) m32 / m16
    bool arith = (esc == 0 || esc == 4) && (reg == 0 || reg == 1 || reg == 4 || reg == 5);
    if (!fld && !fst && !ldcw && !stcw && !fist && !arith) return false;
    emit_off(c, in, S_EA);                                   // offset (FDP)
    add_seg(c, S_A, S_EA, in->mem.seg);                      // linear address
    fixup_t miss[2];
    if (ldcw || stcw) {                                      // control: no #MF check, no pointers
        x_guard(c, sl, true, false, false);
        int n = ftlb_lookup(c, S_A, 2, stcw, miss);
        x_slow_add(c, sl, miss, n);
        if (stcw) {
            emit(c, a64_enc_ldrh(4, R_CPU, OFF_FPU_CW));
            emit(c, a64_enc_str_uxtw(2, 4, 11, S_A));
            return true;
        }
        emit(c, a64_enc_ldr_uxtw(2, 4, 11, S_A));
        emit(c, a64_enc_strh(4, R_CPU, OFF_FPU_CW));
        emit(c, a64_enc_alu(A64_OP_BIC, 5, X_SW, 4));       // unmasked exceptions pending?
        emit(c, a64_enc_ubfx(5, 5, 0, 6));
        mov_imm(c, T0, 0x8080);                              // ES | B
        emit(c, a64_enc_alu(A64_OP_BIC, X_SW, X_SW, T0));
        fixup_t none = branch_fwd(c, a64_enc_cbz_w(5, 0));
        emit(c, a64_enc_alu(A64_OP_ORR, X_SW, X_SW, T0));
        patch_here(c, none);
        emit(c, a64_enc_strh(X_SW, R_CPU, OFF_FPU_SW));
        return true;
    }
    if (arith) {                                             // ST0 = ST0 op m32/m64 real
        int size = esc == 0 ? 4 : 8, aop = reg;
        x_guard(c, sl, false, true, true);
        x_need(c, sl, X_TOP, false);
        int n = ftlb_lookup(c, S_A, size, false, miss);
        x_slow_add(c, sl, miss, n);
        bool rev = aop == 5;                                 // m - ST0
        if (rev) aop = 4;
        x_load_real_ordinary(c, sl, size, rev ? 6 : 8, rev ? 7 : 13);
        x_off(c, 5, X_TOP);
        x_load(c, rev ? 8 : 6, rev ? 13 : 7, 5);
        x_need_ordinary(c, sl, rev ? 8 : 6, rev ? 13 : 7);
        x_arith(c, sl, aop, X_TOP);
        x_finish(c, in, op);
        return true;
    }
    if (fist) {
        int size = esc == 3 ? 4 : 2;
        x_guard(c, sl, false, true, false);
        x_need(c, sl, X_TOP, false);
        int n = ftlb_lookup(c, S_A, size, true, miss);
        x_slow_add(c, sl, miss, n);
        x_off(c, 5, X_TOP);
        x_load(c, 7, 8, 5);
        emit(c, a64_enc_ubfx(13, 8, 0, 15));                 // exponent
        emit(c, a64_enc_lsr_imm(14, 8, 15));                 // sign
        fixup_t zero = branch_fwd(c, a64_enc_cbz_w(13, 0));
        emit(c, a64_enc_add_imm(T0, 13, 1));
        emit(c, a64_enc_ubfx(T0, T0, 15, 1));
        x_slow(c, sl, a64_enc_cbnz_w(T0, 0));                // NaN / infinity
        emit(c, a64_enc_lsr_x_imm(T0, 7, 63));
        x_slow(c, sl, a64_enc_cbz_w(T0, 0));                 // unsupported
        mov_imm(c, T0, 16383);
        emit(c, a64_enc_alu(A64_OP_SUB, 13, 13, T0));        // unbiased exponent (signed)
        emit(c, a64_enc_cmp_imm(13, size == 4 ? 30 : 14));
        x_slow(c, sl, a64_enc_bcond(A64_GT, 0));             // too big: maybe out of range
        emit(c, a64_enc_ldrh(0, R_CPU, OFF_FPU_CW));
        emit(c, a64_enc_ubfx(0, 0, 10, 2));                  // RC
        emit(c, a64_enc_cmp_imm(13, 0));
        fixup_t below1 = branch_fwd(c, a64_enc_bcond(A64_LT, 0));
        emit(c, a64_enc_movz(T0, 63, 0));                    // integer part, fraction at the top
        emit(c, a64_enc_alu(A64_OP_SUB, T0, T0, 13));
        emit(c, X64(a64_enc_lsrv(4, 7, T0)));
        emit(c, a64_enc_add_imm(T0, 13, 1));
        emit(c, X64(a64_enc_lslv(5, 7, T0)));
        fixup_t split = branch_fwd(c, a64_enc_b(0));
        patch_here(c, below1);
        emit(c, a64_enc_movz(4, 0, 0));
        emit(c, a64_enc_mov_x(5, 7));                        // [1/2, 1): the whole significand
        emit(c, a64_enc_add_imm(T0, 13, 1));
        fixup_t half = branch_fwd(c, a64_enc_cbz_w(T0, 0));
        emit(c, a64_enc_movz_x(5, 1, 0));                    // below one half: only "nonzero" matters
        patch_b_here(c, split); patch_here(c, half);
        emit(c, a64_enc_movz(T1, 1, 0));
        emit(c, a64_enc_alu(A64_OP_AND, 6, 4, T1));
        x_round_up(c, 16, 15, 5, 6, 14, 0);
        emit(c, a64_enc_alu(A64_OP_ADD, 4, 4, 16));
        mov_imm(c, T0, size == 4 ? 0x7FFFFFFFu : 0x7FFFu);
        emit(c, a64_enc_cmp_w(4, T0));
        x_slow(c, sl, a64_enc_bcond(A64_HI, 0));             // out of range (or -2^31): general code
        emit(c, a64_enc_alu(A64_OP_SUB, 0, A64_ZR, 4));
        emit(c, a64_enc_cmp_imm(14, 0));
        emit(c, a64_enc_csel(0, 0, 4, A64_NE));
        emit(c, a64_enc_lsl_imm(15, 15, 5));                 // PE
        emit(c, a64_enc_alu_lsl(A64_OP_ORR, 15, 15, 16, 9)); // C1 = rounded up
        fixup_t write = branch_fwd(c, a64_enc_b(0));
        patch_here(c, zero);                                 // exponent 0: zero, or a denormal (slow)
        x_slow(c, sl, a64_enc_cbnz_x(7, 0));
        emit(c, a64_enc_movz(0, 0, 0));
        emit(c, a64_enc_movz(15, 0, 0));
        patch_b_here(c, write);
        emit(c, a64_enc_str_uxtw(size, 0, 11, S_A));
        emit(c, a64_enc_movz(T0, 0x200, 0));
        emit(c, a64_enc_alu(A64_OP_BIC, X_SW, X_SW, T0));
        emit(c, a64_enc_alu(A64_OP_ORR, X_SW, X_SW, 15));
        if (reg == 3) x_pop(c);
        x_finish(c, in, op);
        return true;
    }
    int size = esc == 1 ? 4 : 8;
    x_guard(c, sl, false, fst, false);
    if (fld) {
        x_phys(c, 6, 7);
        x_need(c, sl, 6, true);
    } else {
        x_need(c, sl, X_TOP, false);
    }
    int n = ftlb_lookup(c, S_A, size, fst, miss);
    x_slow_add(c, sl, miss, n);
    if (fld) {
        fixup_t zero, store;
        if (size == 4) {
            emit(c, a64_enc_ldr_uxtw(4, 7, 11, S_A));
            emit(c, a64_enc_ubfx(8, 7, 23, 8));              // exponent
            emit(c, a64_enc_lsr_imm(13, 7, 31));             // sign
            zero = branch_fwd(c, a64_enc_cbz_w(8, 0));
            emit(c, a64_enc_cmp_imm(8, 0xFF));
            x_slow(c, sl, a64_enc_bcond(A64_EQ, 0));         // NaN / infinity
            emit(c, a64_enc_lsl_x_imm(14, 7, 40));
            mov_imm(c, 15, 16383 - 127);
        } else {
            emit(c, a64_enc_ldr_uxtw(8, 7, 11, S_A));
            emit(c, a64_enc_ubfx_x(8, 7, 52, 11));
            emit(c, a64_enc_lsr_x_imm(13, 7, 63));
            zero = branch_fwd(c, a64_enc_cbz_w(8, 0));
            emit(c, a64_enc_cmp_imm(8, 0x7FF));
            x_slow(c, sl, a64_enc_bcond(A64_EQ, 0));
            emit(c, a64_enc_lsl_x_imm(14, 7, 11));
            mov_imm(c, 15, 16383 - 1023);
        }
        emit(c, a64_enc_movz_x(7, 0x8000, 3));               // integer bit
        emit(c, a64_enc_orr_x(7, 7, 14));
        emit(c, a64_enc_alu(A64_OP_ADD, 8, 8, 15));
        emit(c, a64_enc_alu_lsl(A64_OP_ORR, 8, 8, 13, 15));
        emit(c, a64_enc_movz(0, 0, 0));                      // tag: valid
        store = branch_fwd(c, a64_enc_b(0));
        patch_here(c, zero);                                 // exponent 0: zero, or a denormal (slow)
        if (size == 4) emit(c, a64_enc_ubfx(14, 7, 0, 23)); else emit(c, a64_enc_lsl_x_imm(14, 7, 12));
        x_slow(c, sl, size == 4 ? a64_enc_cbnz_w(14, 0) : a64_enc_cbnz_x(14, 0));
        emit(c, a64_enc_movz_x(7, 0, 0));
        emit(c, a64_enc_lsl_imm(8, 13, 15));
        emit(c, a64_enc_movz(0, 1, 0));                      // tag: zero
        patch_b_here(c, store);
        x_off(c, 5, 6);
        x_store(c, 7, 8, 5);
        x_set_tag(c, 6, 0);
        x_set_top(c, 6);
        x_finish(c, in, op);
        return true;
    }
    // FST(P) m32/m64 with RC.
    int shift = size == 4 ? 40 : 11;                         // discarded significand bits
    x_off(c, 5, X_TOP);
    x_load(c, 7, 8, 5);
    emit(c, a64_enc_ubfx(13, 8, 0, 15));                     // exponent
    emit(c, a64_enc_lsr_imm(14, 8, 15));                     // sign
    emit(c, a64_enc_movz(15, 0, 0));                         // status bits to set (PE, C1)
    fixup_t zero = branch_fwd(c, a64_enc_cbz_w(13, 0));
    emit(c, a64_enc_add_imm(T0, 13, 1));
    emit(c, a64_enc_ubfx(T0, T0, 15, 1));
    x_slow(c, sl, a64_enc_cbnz_w(T0, 0));                    // NaN / infinity
    emit(c, a64_enc_lsr_x_imm(T0, 7, 63));
    x_slow(c, sl, a64_enc_cbz_w(T0, 0));                     // unsupported
    mov_imm(c, T0, size == 4 ? 16383 - 127 : 16383 - 1023);
    emit(c, a64_enc_alu(A64_OP_SUB, 13, 13, T0));            // float exponent (may wrap)
    emit(c, a64_enc_lsr_x_imm(4, 7, shift));                 // kept bits
    emit(c, a64_enc_lsl_x_imm(5, 7, 64 - shift));            // discarded bits, at the top
    emit(c, a64_enc_movz(T1, 1, 0));
    emit(c, a64_enc_alu(A64_OP_AND, 6, 4, T1));
    emit(c, a64_enc_ldrh(0, R_CPU, OFF_FPU_CW));
    emit(c, a64_enc_ubfx(0, 0, 10, 2));                      // RC
    x_round_up(c, 16, 15, 5, 6, 14, 0);
    emit(c, X64(a64_enc_alu(A64_OP_ADD, 4, 4, 16)));
    emit(c, a64_enc_lsr_x_imm(T0, 4, 64 - shift));
    fixup_t nocarry = branch_fwd(c, a64_enc_cbz_x(T0, 0));
    emit(c, a64_enc_lsr_x_imm(4, 4, 1));
    emit(c, a64_enc_add_imm(13, 13, 1));
    patch_here(c, nocarry);
    emit(c, a64_enc_sub_imm(T0, 13, 1));
    emit(c, a64_enc_cmp_imm(T0, size == 4 ? 253 : 2045));
    x_slow(c, sl, a64_enc_bcond(A64_HI, 0));                 // overflow / underflow: general code
    if (size == 4) {
        emit(c, a64_enc_ubfx(4, 4, 0, 23));
        emit(c, a64_enc_alu_lsl(A64_OP_ORR, 0, 4, 13, 23));
        emit(c, a64_enc_alu_lsl(A64_OP_ORR, 0, 0, 14, 31));
    } else {
        emit(c, a64_enc_ubfx_x(4, 4, 0, 52));
        emit(c, X64(a64_enc_alu_lsl(A64_OP_ORR, 0, 4, 13, 52)));
        emit(c, X64(a64_enc_alu_lsl(A64_OP_ORR, 0, 0, 14, 63)));
    }
    emit(c, a64_enc_lsl_imm(15, 15, 5));                     // PE
    emit(c, a64_enc_alu_lsl(A64_OP_ORR, 15, 15, 16, 9));     // C1 = rounded up
    fixup_t write = branch_fwd(c, a64_enc_b(0));
    patch_here(c, zero);                                     // exponent 0: zero, or a denormal (slow)
    x_slow(c, sl, a64_enc_cbnz_x(7, 0));
    if (size == 4) emit(c, a64_enc_lsl_imm(0, 14, 31));
    else emit(c, a64_enc_lsl_x_imm(0, 14, 63));
    patch_b_here(c, write);
    emit(c, a64_enc_str_uxtw(size, 0, 11, S_A));
    emit(c, a64_enc_movz(T0, 0x200, 0));
    emit(c, a64_enc_alu(A64_OP_BIC, X_SW, X_SW, T0));
    emit(c, a64_enc_alu(A64_OP_ORR, X_SW, X_SW, 15));
    if (reg == 3) x_pop(c);
    x_finish(c, in, op);
    return true;
}

/* ---- instructions generated inline when nothing unusual happens ----
 * These have a C version in helpers.c as well; the unusual cases (and, for some, whole forms)
 * go there. tr_inline returns ST_FAIL, with nothing emitted, for what it doesn't handle. */

// Branches in `f` run the C version of the instruction and come back here.
static bool else_helper(ctx_t *c, const insn_t *in, const fixup_t *f, int n)
{
    const jit_hrec_t *rec = new_rec(c, in);
    if (!rec) { c->e.overflow = true; return false; }
    cold_t *k = cold_new(c, COLD_HELPER);
    for (int i = 0; i < n; i++) k->site[k->n++] = f[i];
    k->rec = rec;
    k->back = c->e.p;
    return true;
}

// The materialized flags become w0.
static void set_eflags_w0(ctx_t *c)
{
    st(c, 0, OFF_EFLAGS);
    st(c, A64_ZR, OFF_CC_OP);                                // CC_OP_EFLAGS
    c->cc_known = 0;                                         // (a C version of the instruction may leave lazy flags)
    c->nz = 0;
}

// BT BTS BTR BTC, 32-bit. CF = the bit, the other flags stay.
static step_t tr_bt(ctx_t *c, const insn_t *in)
{
    if (in->dst.size != 4) return ST_FAIL;
    bool to_mem = in->dst.kind == OPK_MEM, imm = in->src.kind == OPK_IMM, wr = in->op != OP_BT;
    bool live = to_mem || flags_live(c, in);
    int cond = live ? next_cond(c, in) : -1, ea = -1, v, n = (int)(in->imm & 31u);
    if (to_mem) {
        ea = emit_ea(c, in);
        if (!imm) {                                          // the bit offset reaches beyond the operand
            emit(c, a64_enc_asr_imm(T0, HOST(in->src.reg), 5));
            emit(c, a64_enc_alu_lsl(A64_OP_ADD, S_EA, ea, T0, 2));
            ea = S_EA;
        }
        if (wr) rmw_read(c, ea, 4, S_A); else call_read(c, ea, 4, S_A);
        v = S_A;
    } else {
        v = HOST(in->dst.reg);
    }
    if (imm) {
        emit(c, a64_enc_ubfx(S_X, v, n, 1));
    } else {
        emit(c, a64_enc_lsrv(S_X, v, HOST(in->src.reg)));    // count mod 32
        emit(c, a64_enc_ubfx(S_X, S_X, 0, 1));
    }
    if (wr) {
        int rd = dest_reg(&in->dst, S_R);
        emit(c, a64_enc_movz(S_B, 1, 0));
        emit(c, imm ? a64_enc_lsl_imm(S_B, S_B, n) : a64_enc_lslv(S_B, S_B, HOST(in->src.reg)));
        emit(c, a64_enc_alu(in->op == OP_BTS ? A64_OP_ORR : in->op == OP_BTR ? A64_OP_BIC : A64_OP_EOR, rd, v, S_B));
        if (to_mem) rmw_write(c, ea, rd, 4, TAIL_LATER);
    }
    if (!live) return ST_NEXT;
    bl_to(c, c->j->stub_flags);
    emit(c, a64_enc_bfi(0, S_X, 0, 1));
    set_eflags_w0(c);
    c->cc_known = CC_IN_EFLAGS;
    if (cond >> 1 == 1) { emit(c, a64_enc_cmp_imm(S_X, 0)); set_nz(c, K_BIT, 2); }
    return ST_NEXT;
}

static step_t tr_div(ctx_t *c, const insn_t *in)             // DIV / IDIV r/m32; flags stay
{
    if (in->dst.size != 4) return ST_FAIL;
    bool sgn = in->op == OP_IDIV;
    fixup_t f[2];
    int v = load_op(c, in, &in->dst, has_mem(in) ? emit_ea(c, in) : -1, S_B);
    f[0] = branch_fwd(c, a64_enc_cbz_w(v, 0));               // #DE
    if (sgn) { emit(c, a64_enc_sxtw(S_A, v)); v = S_A; }
    emit(c, A64_X | a64_enc_alu_lsl(A64_OP_ORR, S_X, HOST(R_EAX), HOST(R_EDX), 32));
    emit(c, A64_X | (sgn ? a64_enc_sdiv(S_R, S_X, v) : a64_enc_udiv(S_R, S_X, v)));
    if (sgn) {
        emit(c, a64_enc_cmp_x_sxtw(S_R, S_R));               // the quotient must fit (INT64_MIN / -1 doesn't)
        f[1] = branch_fwd(c, a64_enc_bcond(A64_NE, 0));
    } else {
        emit(c, a64_enc_lsr_x_imm(T0, S_R, 32));
        f[1] = branch_fwd(c, a64_enc_cbnz_w(T0, 0));
    }
    emit(c, a64_enc_msub_x(S_X, S_R, v, S_X));
    emit(c, a64_enc_mov_w(HOST(R_EAX), S_R));
    emit(c, a64_enc_mov_w(HOST(R_EDX), S_X));
    return else_helper(c, in, f, 2) ? ST_NEXT : ST_FAIL;
}

// ROL / ROR of a 32-bit register, and SHLD / SHRD of 32-bit registers when the flags don't matter.
static step_t tr_rotate(ctx_t *c, const insn_t *in)
{
    bool left = in->op == OP_ROL || in->op == OP_SHLD, dbl = in->op == OP_SHLD || in->op == OP_SHRD;
    const operand_t *cnt = dbl ? &in->src2 : &in->src;
    if (in->dst.kind != OPK_REG || in->dst.size != 4 || (dbl && in->src.kind != OPK_REG)) return ST_FAIL;
    int rd = HOST(in->dst.reg), n = (int)(in->imm & 31u);
    bool live = flags_live(c, in);
    if (cnt->kind != OPK_IMM) {
        if (live || dbl) return ST_FAIL;
        int by = HOST(R_ECX);
        if (left) { emit(c, a64_enc_alu(A64_OP_SUB, T0, A64_ZR, by)); by = T0; }
        emit(c, a64_enc_rorv(rd, rd, by));
        return ST_NEXT;
    }
    if (n == 0) return ST_NEXT;
    if (dbl) {
        if (live) return ST_FAIL;
        int s = HOST(in->src.reg);
        emit(c, left ? a64_enc_extr(rd, rd, s, 32 - n) : a64_enc_extr(rd, s, rd, n));
        return ST_NEXT;
    }
    emit(c, a64_enc_extr(rd, rd, rd, left ? 32 - n : n));
    if (!live) return ST_NEXT;
    // CF = the bit that went round, OF = top bit ^ CF (ROL), top two bits differ (ROR); the rest stays.
    bl_to(c, c->j->stub_flags);
    emit(c, a64_enc_lsr_imm(T0, rd, 31));
    emit(c, a64_enc_ubfx(T1, rd, left ? 0 : 30, 1));
    emit(c, a64_enc_bfi(0, left ? T1 : T0, 0, 1));
    emit(c, a64_enc_alu(A64_OP_EOR, T0, T0, T1));
    emit(c, a64_enc_bfi(0, T0, 11, 1));
    set_eflags_w0(c);
    return ST_NEXT;
}

static step_t tr_inline(ctx_t *c, const insn_t *in)
{
    fixup_t f[2];
    bool stack = c->ss32 && c->flat && c->j->fastmem && in->opsize == 4;
    switch (in->op) {
    case OP_BT: case OP_BTS: case OP_BTR: case OP_BTC: return tr_bt(c, in);
    case OP_DIV: case OP_IDIV: return tr_div(c, in);
    case OP_ROL: case OP_ROR: case OP_SHLD: case OP_SHRD: return tr_rotate(c, in);
    case OP_CBW:                                             // CWDE
        if (in->opsize != 4) return ST_FAIL;
        emit(c, a64_enc_sxth(HOST(R_EAX), HOST(R_EAX)));
        return ST_NEXT;
    case OP_CWD:                                             // CDQ
        if (in->opsize != 4) return ST_FAIL;
        emit(c, a64_enc_asr_imm(HOST(R_EDX), HOST(R_EAX), 31));
        return ST_NEXT;
    case OP_BSWAP:
        emit(c, a64_enc_rev(HOST(in->dst.reg), HOST(in->dst.reg)));
        return ST_NEXT;
    case OP_CMPXCHG: {
        if (in->dst.kind != OPK_MEM || in->dst.size != 4) return ST_FAIL;
        int ea = emit_ea(c, in), eax = HOST(R_EAX);
        rmw_read(c, ea, 4, S_A);
        emit(c, a64_enc_alu(A64_OP_SUBS, S_R, S_A, eax));    // flags of CMP dest, EAX
        emit(c, a64_enc_csel(S_B, HOST(in->src.reg), S_A, A64_EQ));
        rmw_write(c, ea, S_B, 4, TAIL_LATER);                // the bus always sees a write
        st_srcs(c, S_A, eax);
        nz_from_regs(c, K_SUB, 4, S_A, eax, S_R, next_cond(c, in));
        emit(c, a64_enc_mov_w(eax, S_A));                    // (the same value if they were equal)
        set_cc(c, CC_OP_SUB8, 4, S_R);
        return ST_NEXT;
    }
    case OP_XADD: {
        if (in->dst.kind != OPK_MEM || in->dst.size != 4) return ST_FAIL;
        int ea = emit_ea(c, in), r = HOST(in->src.reg);
        rmw_read(c, ea, 4, S_A);
        emit(c, a64_enc_alu(A64_OP_ADD, S_R, S_A, r));
        rmw_write(c, ea, S_R, 4, TAIL_LATER);
        st_srcs(c, S_A, r);
        emit(c, a64_enc_mov_w(r, S_A));
        set_cc(c, CC_OP_ADD8, 4, S_R);
        return ST_NEXT;
    }
    case OP_PUSHA:
        if (!stack) return ST_FAIL;
        emit(c, a64_enc_sub_imm(S_X, HOST(R_ESP), 32));
        ftlb_lookup(c, S_X, 32, true, f);
        emit(c, a64_enc_add_x_lsl(11, 11, S_X, 0));
        for (int k = 0; k < 4; k++) emit(c, a64_enc_stp_w(HOST(7 - 2 * k), HOST(6 - 2 * k), 11, 8u * (uint32_t)k));
        emit(c, a64_enc_mov_w(HOST(R_ESP), S_X));
        return else_helper(c, in, f, 1) ? ST_NEXT : ST_FAIL;
    case OP_POPA:
        if (!stack) return ST_FAIL;
        ftlb_lookup(c, HOST(R_ESP), 32, false, f);
        emit(c, a64_enc_add_x_lsl(11, 11, HOST(R_ESP), 0));
        emit(c, a64_enc_ldp_w(HOST(R_EDI), HOST(R_ESI), 11, 0));
        emit(c, a64_enc_ldr_w(HOST(R_EBP), 11, 8));          // the ESP image is skipped
        emit(c, a64_enc_ldp_w(HOST(R_EBX), HOST(R_EDX), 11, 16));
        emit(c, a64_enc_ldp_w(HOST(R_ECX), HOST(R_EAX), 11, 24));
        emit(c, a64_enc_add_imm(HOST(R_ESP), HOST(R_ESP), 32));
        return else_helper(c, in, f, 1) ? ST_NEXT : ST_FAIL;
    case OP_PUSHF:
        if (in->opsize != 4) return ST_FAIL;
        bl_to(c, c->j->stub_flags);
        mov_imm(c, T0, 0x00FCFFFFu);                         // VM and RF read as 0
        emit(c, a64_enc_alu(A64_OP_AND, S_A, 0, T0));
        push_reg(c, S_A, 4, TAIL_ESP);
        return ST_NEXT;
    case OP_POPF: {
        if (!stack || !c->cpl0 || !c->code32) return ST_FAIL;
        call_read(c, HOST(R_ESP), 4, S_A);
        bl_to(c, c->j->stub_flags);
        emit(c, a64_enc_alu(A64_OP_EOR, T0, 0, S_A));        // only ordinary flags may change here
        mov_imm(c, T1, EFL_CF | EFL_PF | EFL_AF | EFL_ZF | EFL_SF | EFL_IF | EFL_DF | EFL_OF);
        emit(c, a64_enc_alu(A64_OP_BIC, T0, T0, T1));
        f[0] = branch_fwd(c, a64_enc_cbnz_w(T0, 0));
        emit(c, a64_enc_mov_w(0, S_A));
        set_eflags_w0(c);
        emit(c, a64_enc_add_imm(HOST(R_ESP), HOST(R_ESP), 4));
        if (!else_helper(c, in, f, 1)) return ST_FAIL;       // (always leaves the block)
        // An interrupt that was waiting for IF?
        emit(c, a64_enc_ldrb(T1, R_CPU, OFF_INTR_LINE));
        emit(c, a64_enc_alu_lsr(A64_OP_AND, T1, T1, S_A, 9));
        f[0] = branch_fwd(c, a64_enc_cbnz_w(T1, 0));
        cold_t *k = cold_new(c, COLD_EXIT);
        k->site[k->n++] = f[0];
        k->next = seq_eip(c, in);
        return ST_NEXT;
    }
    case OP_MOV:
        if (in->src.kind != OPK_CR || !c->cpl0 || in->src.reg == 1 || in->src.reg > 4 || in->dst.kind != OPK_REG) return ST_FAIL;
        ld(c, HOST(in->dst.reg), in->src.reg == 0 ? OFF_CR0 : OFF_CR0 + 4u * (in->src.reg - 1u));
        return ST_NEXT;
    default:
        return ST_FAIL;
    }
}

static void simd_reload(ctx_t *c, const cold_t *k);

static uint32_t fpu_fop(const insn_t *in)
{
    return (uint32_t)(in->opcode & 7) << 8 | (uint32_t)in->mod << 6 | (uint32_t)in->reg << 3 | (uint32_t)in->rm;
}

// The C path of an x87 instruction: the lean entry point, then, if it declines, the full helper.
// Ends with branches to `back` (or falls through when back is NULL).
static void emit_fpu_c(ctx_t *c, const jit_hrec_t *rec, uint32_t *back, const cold_t *k0)
{
    const insn_t *in = &rec->in;
    uint32_t op = fpu_fop(in);
    if (in->mod != 3) {
        emit_off(c, in, 2);                                  // w2 = offset within the segment
        add_seg(c, 1, 2, in->mem.seg);                       // w1 = linear address
        mov_imm(c, 3, rec->eip);
        mov_imm(c, 4, op | (uint32_t)in->mem.seg << 16);
        call(c, (const void *)fpu_jit_mem);
    } else {
        mov_imm(c, 1, rec->eip);
        mov_imm(c, 2, op);
        call(c, (const void *)fpu_jit_reg);
    }
    if (back) {
        simd_reload(c, k0);
        branch_to(c, a64_enc_cbz_w(0, 0), back);
        call_helper(c, rec);
        simd_reload(c, k0);
        branch_to(c, a64_enc_cbz_w(0, 0), back);
        branch_to(c, a64_enc_b(0), c->j->exit_stub);
        return;
    }
    fixup_t done = branch_fwd(c, a64_enc_cbz_w(0, 0));
    call_helper(c, rec);
    fixup_t f = branch_fwd(c, a64_enc_cbnz_w(0, 0));
    cold_t *k = cold_new(c, COLD_RET);
    k->site[k->n++] = f;
    patch_here(c, done);
}

static step_t tr_fpu(ctx_t *c, const insn_t *in)
{
    c->simd = 0;
    c->vm = 0;                                               // (the MMX registers are x87's)
    const jit_hrec_t *rec = new_rec(c, in);
    if (!rec) return ST_FAIL;
    slowlist_t *sl = &c->j->sl[c->insns];
    sl->n = 0;
    if (c->j->x87_inline && x87_inline(c, in, fpu_fop(in), sl)) {
        cold_t *k = cold_new(c, COLD_FPU);
        k->rec = rec;
        k->sl = (int)c->insns;
        k->back = c->e.p;
        return ST_NEXT;
    }
    emit_fpu_c(c, rec, NULL, NULL);
    return ST_NEXT;
}

#include "jit_simd.h"

// Emit everything collected in c->cold (which may grow on the way), then the code an invalidated
// block sends its callers to. Returns the latter.
static const uint32_t *emit_cold(ctx_t *c, uint32_t start_eip)
{
    jit_t *j = c->j;
    for (int i = 0; i < c->n_cold; i++) {
        cold_t k = c->cold[i];
        if (k.slot) {                                        // a chain slot not linked yet
            if (!c->e.overflow) *k.slot = a64_enc_b((int32_t)(c->e.p - k.slot));
            emit(c, a64_enc_adr(T1, (int32_t)((k.slot - c->e.p) * 4)));
            emit(c, a64_enc_str_x(T1, R_CPU, OFF_CHAIN_FROM));
        }
        if (k.kind == COLD_FPU || k.kind == COLD_SIMD) for (int f = 0; f < j->sl[k.sl].n; f++) patch_here(c, j->sl[k.sl].f[f]);
        for (int f = 0; f < k.n; f++) patch_here(c, k.site[f]);
        switch ((cold_kind_t)k.kind) {
        case COLD_READ:
            mov_imm(c, T0, k.eip);                           // page faults report this instruction
            emit(c, a64_enc_mov_w(1, k.addr));
            emit(c, a64_enc_movz(2, (uint16_t)k.size, 0));
            bl_to(c, j->stub_read);
            mov(c, k.val, 0);
            if (k.rmw) emit(c, a64_enc_movz_x(11, 0, 0));    // the write goes the slow way, too
            simd_reload(c, &k);
            branch_to(c, a64_enc_b(0), k.back);
            break;
        case COLD_WRITE:
            mov_imm(c, T0, k.eip);
            emit(c, a64_enc_mov_w(1, k.addr));
            emit(c, a64_enc_mov_w(2, k.val));
            emit(c, a64_enc_movz(3, (uint16_t)k.size, 0));
            bl_to(c, j->stub_write);
            simd_reload(c, &k);
            if (k.tail == TAIL_LATER || k.tail == TAIL_IGNORE) { branch_to(c, a64_enc_b(0), k.back); break; }
            // Self-modifying code: if the store hit translated code, finish the instruction and
            // leave the block; the rest of it may be stale.
            emit(c, a64_enc_ldrb(T0, R_CPU, OFF_SMC));
            branch_to(c, a64_enc_cbz_w(T0, 0), k.back);
            if (k.tail == TAIL_ESP) st_reg(c, S_X, R_ESP, c->ss32 ? 4 : 2);
            if (k.tail == TAIL_CC) { st_srcs(c, k.cc_src1, k.cc_src2); st_op_dst(c, k.cc_op, k.cc_dst); }
            emit(c, a64_enc_strb(A64_ZR, R_CPU, OFF_SMC));
            leave(c, k.next, JIT_EXIT_OK);
            break;
        case COLD_SMC:
            emit(c, a64_enc_strb(A64_ZR, R_CPU, OFF_SMC));
            leave(c, k.next, JIT_EXIT_OK);
            break;
        case COLD_RET:
            branch_to(c, a64_enc_b(0), j->exit_stub);
            break;
        case COLD_EXIT:
            leave(c, k.next, JIT_EXIT_OK);
            break;
        case COLD_DYN:
            st(c, k.val, OFF_EIP);
            emit(c, a64_enc_movz(0, JIT_EXIT_OK, 0));
            branch_to(c, a64_enc_b(0), j->exit_stub);
            break;
        case COLD_CHAIN: {
            bool sti = c->sti, dyn = c->dyn_exit;
            jit_exit_t x = c->exit;
            c->sti = k.sti;
            finish_chain(c, k.next);
            c->sti = sti; c->dyn_exit = dyn; c->exit = x;
            break;
        }
        case COLD_FPU:
            emit_fpu_c(c, k.rec, k.back, &k);
            break;
        case COLD_SIMD:
            call_helper(c, k.rec);
            if (k.val) simd_reload_nzcv(c);
            simd_reload(c, &k);
            branch_to(c, a64_enc_b(0), k.back);
            break;
        case COLD_HELPER:
            call_helper(c, k.rec);
            simd_reload(c, &k);
            branch_to(c, a64_enc_cbz_w(0, 0), k.back);
            branch_to(c, a64_enc_b(0), j->exit_stub);
            break;
        }
    }
    const uint32_t *stale = c->e.p;
    leave(c, start_eip, JIT_EXIT_OK);
    return stale;
}

// The code shared by all blocks, at the start of the buffer (kept across flushes).
static void emit_stubs(jit_t *j)
{
    ctx_t c = { .e = { j->buf, j->buf + j->buf_words, false }, .j = j };
    // uint32_t enter(cpu_t *cpu, const uint32_t *code)
    j->stub_enter = c.e.p;
    emit(&c, a64_enc_stp_pre(19, 20, A64_SP, -FRAME_SIZE));
    for (int k = 0; k < 4; k++) emit(&c, a64_enc_stp_off(21 + 2 * k, 22 + 2 * k, A64_SP, 16 + 16 * k));
    emit(&c, a64_enc_str_x(30, A64_SP, 80));
    emit(&c, a64_enc_mov_x(R_CPU, 0));
    for (int k = 0; k < 4; k++) emit(&c, a64_enc_ldp_w(HOST(2 * k), HOST(2 * k + 1), R_CPU, OFF_GPR(2 * k)));
    emit(&c, a64_enc_br(1));

    // Leave generated code: w0 = exit code; at stub_exit_eip also w9 = eip.
    j->stub_exit_eip = c.e.p;
    st(&c, T0, OFF_EIP);
    j->exit_stub = c.e.p;
    for (int k = 0; k < 4; k++) emit(&c, a64_enc_stp_w(HOST(2 * k), HOST(2 * k + 1), R_CPU, OFF_GPR(2 * k)));
    emit(&c, a64_enc_ldr_x(30, A64_SP, 80));
    for (int k = 0; k < 4; k++) emit(&c, a64_enc_ldp_off(21 + 2 * k, 22 + 2 * k, A64_SP, 16 + 16 * k));
    emit(&c, a64_enc_ldp_post(19, 20, A64_SP, FRAME_SIZE));
    emit(&c, A64_RET);

    // Calls into C. spill: write the guest registers back first; reload: read them again after.
    const struct { uint32_t **where; const void *fn; bool eip, spill, reload; } CALLS[] = {
        { &j->stub_read,     (const void *)h_read,      true,  true,  false },
        { &j->stub_write,    (const void *)h_write,     true,  true,  false },
        { &j->stub_helper,   (const void *)helper_exec, false, true,  true },
        { &j->stub_call_gpr, NULL,                      false, true,  true },
        { &j->stub_call,     NULL,                      false, false, false },   // address in x16
    };
    for (unsigned i = 0; i < sizeof CALLS / sizeof CALLS[0]; i++) {
        *CALLS[i].where = c.e.p;
        if (CALLS[i].eip) st(&c, T0, OFF_EIP);
        emit(&c, a64_enc_stp_off(S_A, S_B, A64_SP, FRAME_SAVE));
        emit(&c, a64_enc_stp_off(S_R, S_X, A64_SP, FRAME_SAVE + 16));
        emit(&c, a64_enc_str_x(30, A64_SP, FRAME_SAVE + 32));
        if (CALLS[i].spill)
            for (int k = 0; k < 4; k++) emit(&c, a64_enc_stp_w(HOST(2 * k), HOST(2 * k + 1), R_CPU, OFF_GPR(2 * k)));
        emit(&c, a64_enc_mov_x(0, R_CPU));
        if (CALLS[i].fn) a64_mov_imm64(&c.e, R_CALL, (uint64_t)(uintptr_t)CALLS[i].fn);
        emit(&c, a64_enc_blr(R_CALL));
        if (CALLS[i].reload)
            for (int k = 0; k < 4; k++) emit(&c, a64_enc_ldp_w(HOST(2 * k), HOST(2 * k + 1), R_CPU, OFF_GPR(2 * k)));
        emit(&c, a64_enc_ldp_off(S_A, S_B, A64_SP, FRAME_SAVE));
        emit(&c, a64_enc_ldp_off(S_R, S_X, A64_SP, FRAME_SAVE + 16));
        emit(&c, a64_enc_ldr_x(30, A64_SP, FRAME_SAVE + 32));
        emit(&c, A64_RET);
    }

    // w0 = CF when the block doesn't know the current lazy-flag op (typically INC/DEC early in a
    // block): the common ones here, the rest in C.
    j->stub_cf = c.e.p;
    ld(&c, T0, OFF_CC_OP);
    emit(&c, a64_enc_ldp_w(11, 12, R_CPU, OFF_CC_SRC1));
    emit(&c, a64_enc_cmp_imm(T0, CC_OP_SUB32));
    fixup_t f = branch_fwd(&c, a64_enc_bcond(A64_NE, 0));
    emit(&c, a64_enc_cmp_w(11, 12));
    emit(&c, a64_enc_cset(0, A64_LO));
    emit(&c, A64_RET);
    patch_here(&c, f);
    emit(&c, a64_enc_sub_imm(T1, T0, CC_OP_INC8));
    emit(&c, a64_enc_cmp_imm(T1, CC_OP_DEC32 - CC_OP_INC8));
    f = branch_fwd(&c, a64_enc_bcond(A64_HI, 0));
    emit(&c, a64_enc_mov_w(0, 11));
    emit(&c, A64_RET);
    patch_here(&c, f);
    emit(&c, a64_enc_sub_imm(T1, T0, CC_OP_LOGIC8));
    emit(&c, a64_enc_cmp_imm(T1, CC_OP_LOGIC32 - CC_OP_LOGIC8));
    f = branch_fwd(&c, a64_enc_bcond(A64_HI, 0));
    emit(&c, a64_enc_movz(0, 0, 0));
    emit(&c, A64_RET);
    patch_here(&c, f);
    emit(&c, a64_enc_cmp_imm(T0, CC_OP_ADD32));
    f = branch_fwd(&c, a64_enc_bcond(A64_NE, 0));
    emit(&c, a64_enc_cmn_w(11, 12));
    emit(&c, a64_enc_cset(0, A64_HS));
    emit(&c, A64_RET);
    patch_here(&c, f);
    a64_mov_imm64(&c.e, R_CALL, (uint64_t)(uintptr_t)cpu_get_cf);
    branch_to(&c, a64_enc_b(0), j->stub_call);

    // w0 = EFLAGS with the lazy flags worked out (cpu_t unchanged)
    j->stub_flags = c.e.p;
    ld(&c, T0, OFF_CC_OP);
    ld(&c, 0, OFF_EFLAGS);
    f = branch_fwd(&c, a64_enc_cbnz_w(T0, 0));
    emit(&c, A64_RET);
    patch_here(&c, f);
    a64_mov_imm64(&c.e, R_CALL, (uint64_t)(uintptr_t)cpu_calc_flags);
    branch_to(&c, a64_enc_b(0), j->stub_call);

    static const int AOP[3] = { 0, 1, 4 };
    for (int k = 0; k < 3; k++) {
        j->x87_core[k] = c.e.p;
        slowlist_t sl = { .n = 0 };
        x_arith_compute(&c, &sl, AOP[k]);
        emit(&c, a64_enc_movz(0, 0, 0));
        emit(&c, A64_RET);
        for (int i = 0; i < sl.n; i++) patch_here(&c, sl.f[i]);
        emit(&c, a64_enc_movz(0, 1, 0));
        emit(&c, A64_RET);
    }
    j->stub_words = (uint32_t)(c.e.p - j->buf);
}

static bool lockable(op_t op)
{
    switch (op) {
    case OP_ADD: case OP_ADC: case OP_AND: case OP_BTC: case OP_BTR: case OP_BTS:
    case OP_CMPXCHG: case OP_CMPXCHG8B: case OP_DEC: case OP_INC: case OP_NEG: case OP_NOT:
    case OP_OR: case OP_SBB: case OP_SUB: case OP_XOR: case OP_XADD: case OP_XCHG:
        return true;
    default:
        return false;
    }
}

static step_t translate_insn(ctx_t *c, const insn_t *in)
{
    // LOCK: guest CPUs run round-robin on one host thread and switch only between
    // blocks, so a plain read-modify-write is already atomic. (Per-CPU host threads
    // will need LSE atomics here.) REP is ignored on non-string instructions.
    if (in->lock && !(lockable(in->op) && in->dst.kind == OPK_MEM)) return ST_INVALID;

    // c->cc_known stays valid across inline instructions: those that change flags all
    // go through set_cc(), which updates it (after reading the old CF if they need it).
    // C helpers and CLC/STC/CMC change flags behind its back.
    if (!c->j->inline_flags) c->cc_known = 0;

    bool ends;
    if (c->j->inline_alu) {
        if (in->op == OP_SHL || in->op == OP_SHR || in->op == OP_SAR) return tr_shift(c, in);
        if ((in->op == OP_MUL || in->op == OP_IMUL) && in->dst.size == 4 && in->dst.kind != OPK_NONE &&
            (in->src.kind == OPK_NONE || in->dst.kind == OPK_REG))
            return tr_mul(c, in);
    }
    if (in->op == OP_FPU && c->j->x87_direct && fpu_jit_handles(in)) {
        c->cc_known = 0;
        return tr_fpu(c, in);
    }
    if (c->j->inline_more) {
        uint32_t *at = c->e.p;
        step_t s = tr_inline(c, in);
        if (s != ST_FAIL) return s;
        c->e.p = at;
    }
    if (in->op == OP_SIMD && c->j->inline_simd && c->j->fastmem && simd_allowed(c->cpu, in)) {
        step_t s = tr_simd(c, in);
        if (s != ST_FAIL) return s;
    }
    if (helper_supports(in, &ends)) {
        c->cc_known = 0;
        return tr_helper(c, in, ends);
    }

    switch (in->op) {
    case OP_NOP:
        // PAUSE (F3 90) in a spin loop: let the other CPUs run (the lock holder among them).
        if (in->rep == 1 && c->j->pause_yields) { finish_at(c, seq_eip(c, in), JIT_EXIT_REQUEST); return ST_END; }
        return ST_NEXT;
    case OP_MOV:  return tr_mov(c, in);
    case OP_ADD: case OP_ADC: case OP_SUB: case OP_SBB: case OP_CMP:
    case OP_AND: case OP_OR:  case OP_XOR: case OP_TEST:
        return tr_alu(c, in);
    case OP_INC: case OP_DEC: return tr_incdec(c, in);
    case OP_NOT: case OP_NEG: return tr_notneg(c, in);
    case OP_XCHG: return tr_xchg(c, in);
    case OP_MOVZX: case OP_MOVSX: return tr_movx(c, in);
    case OP_LEA:  return tr_lea(c, in);
    case OP_PUSH: return tr_push(c, in);
    case OP_POP:  return tr_pop(c, in);
    case OP_CALL: return tr_call(c, in);
    case OP_JMP:  return tr_jmp(c, in);
    case OP_RET:  return tr_ret(c, in);
    case OP_LEAVE: return tr_leave(c, in);
    case OP_CLI:  return tr_flagbit(c, EFL_IF, false);
    case OP_STI:  return tr_flagbit(c, EFL_IF, true);
    case OP_CLD:  return tr_flagbit(c, EFL_DF, false);
    case OP_STD:  return tr_flagbit(c, EFL_DF, true);
    case OP_CLC:  return tr_carry(c, A64_OP_BIC);
    case OP_STC:  return tr_carry(c, A64_OP_ORR);
    case OP_CMC:  return tr_carry(c, A64_OP_EOR);
    case OP_JCC:  return tr_jcc(c, in);
    case OP_LOOP: case OP_LOOPE: case OP_LOOPNE: case OP_JCXZ: return tr_loop(c, in);
    case OP_SETCC: return tr_setcc(c, in);
    case OP_CMOVCC: return tr_cmov(c, in);

    default:
        return ST_FAIL;
    }
}

// Translate the block at linear address lin (physical phys). Blocks never cross a
// 4 KB page (the last instruction may straddle into the next one). A block embeds
// absolute eips, so it is only valid at the CS:EIP it was translated for (the cache
// key includes them); other address spaces mapping the same page there can share it.
static bool translate(jit_t *j, cpu_t *cpu, uint32_t lin, uint32_t phys, jit_block_info *info,
                      uint32_t pages_out[2], int *n_pages_out)
{
    size_t free_words = (size_t)((j->buf + j->buf_words) - j->top);
    if (free_words < MIN_FREE_WORDS || j->n_entries >= MAX_ENTRIES) {
        j->flush_full++;
        j->flush_other--;
        jit_flush(j);
    }

    bool code32 = cpu_code32(cpu);
    // The first instruction may fault (#PF) while being fetched: do that before the
    // code buffer is made writable (a fault longjmps out of here).
    {
        uint8_t first[X86_MAX_INSN_LEN];
        insn_t tmp;
        size_t got = cpu_fetch(cpu, lin, first, sizeof first, false);
        if (got < sizeof first && decode_insn(first, got, code32, &tmp) == 0)
            cpu_fetch(cpu, lin + (uint32_t)got, first + got, 1, true);   // faults on the missing byte
    }

    uint32_t *start = j->top;
    static cold_t cold[MAX_COLD];                            // (one thread translates)
    la_t la[LOOKAHEAD];
    for (int k = 0; k < LOOKAHEAD; k++) la[k].valid = false;
    ctx_t c = {
        .e = { start, j->buf + j->buf_words, false },
        .j = j,
        .cpu = cpu,
        .cold = cold,
        .la = la,
        .eip = cpu->eip,
        .code32 = code32,
        .ss32 = cpu_stack32(cpu),
        .user = cpu->cpl == 3,
        .flat = (block_mode(cpu) & MODE_FLAT) != 0,
        .cpl0 = (block_mode(cpu) & MODE_CPL0) != 0,
        .cs_base = cpu->seg[S_CS].base,
        .lin_page = lin & ~0xFFFu,
        .mode = block_mode(cpu),
    };
    uint32_t cs_base = cpu->seg[S_CS].base;
    uint32_t pages[2] = { phys & ~0xFFFu, 0 };
    int n_pages = 1;

    write_begin(j);
    for (;;) {
        uint32_t ilin = cs_base + c.eip;
        if (c.insns && ((ilin ^ lin) & ~0xFFFu)) { finish_chain(&c, c.eip); break; }   // next page
        uint8_t bytes[X86_MAX_INSN_LEN];
        size_t got = sizeof bytes;
        insn_t in;
        int len;
        const la_t *l = decode_at(&c, c.eip);                // perhaps already looked at
        if (l) {
            in = l->in;
            len = l->len;
        } else {
            got = cpu_fetch(cpu, ilin, bytes, sizeof bytes, false);
            len = decode_insn(bytes, got, c.code32, &in);
        }

        if (len == 0 && got < sizeof bytes && c.insns) { finish(&c, JIT_EXIT_OK); break; }  // not fetchable yet
        if (len == 0 || in.op == OP_INVALID) {
            finish(&c, JIT_EXIT_INVALID);
            break;
        }
        if (n_pages == 1 && ((ilin + (uint32_t)len - 1) ^ ilin) & ~0xFFFu) {   // straddles into the next page
            uint32_t p2;
            if (cpu_fetch_phys(cpu, ilin + (uint32_t)len - 1, false, &p2)) pages[n_pages++] = p2 & ~0xFFFu;
        }
        uint32_t *insn_start = c.e.p;
        int cold_start = c.n_cold;
        uint32_t next = c.code32 ? c.eip + (uint32_t)len : ((c.eip + (uint32_t)len) & 0xFFFF);
        c.wrote_mem = false;
        step_t s = translate_insn(&c, &in);
        for (int k = cold_start; k < c.n_cold; k++) if (cold[k].kind == COLD_WRITE) cold[k].next = next;
        if (s == ST_NEXT && c.wrote_mem) {
            // Self-modifying code: if this instruction's stores hit translated code,
            // leave the block now; the rest of it may be stale.
            emit(&c, a64_enc_ldrb(T0, R_CPU, OFF_SMC));
            fixup_t f = branch_fwd(&c, a64_enc_cbnz_w(T0, 0));
            cold_t *k = cold_new(&c, COLD_SMC);
            k->site[k->n++] = f;
            k->next = next;
        }
        if (s == ST_FAIL || s == ST_INVALID) {
            c.e.p = insn_start;          // drop any partial code for this instruction
            c.n_cold = cold_start;
            c.e.overflow = false;
            finish(&c, s == ST_INVALID ? JIT_EXIT_INVALID : JIT_EXIT_UNSUPPORTED);
            break;
        }
        c.insns++;
        c.bytes += (uint32_t)len;
        if (s == ST_END) break;

        c.eip += (uint32_t)len;
        if (!c.code32) c.eip &= 0xFFFF;
        // STI enables interrupts after the next instruction: end the block right there,
        // so a pending interrupt is taken in the one-instruction window (sti; nop; cli).
        if (c.sti) { finish_chain(&c, c.eip); break; }
        c.sti = in.op == OP_STI;
        if (c.insns >= (j->single_step ? 1u : MAX_BLOCK_INSNS)) { finish_chain(&c, c.eip); break; }
        if (c.e.overflow) break;
    }
    const uint32_t *stale = emit_cold(&c, cpu->eip);
    size_t nwords = (size_t)(c.e.p - start);
    write_end(j, start, nwords);
    if (c.e.overflow) return false;
    j->top = c.e.p;
    j->translated++;

    // The caller registers the pages the block was decoded from (insert()).
    pages_out[0] = pages[0];
    pages_out[1] = pages[1];
    *n_pages_out = n_pages;

    info->code = start;
    info->stale = stale;
    info->nwords = (uint32_t)nwords;
    info->guest_insns = c.insns;
    info->guest_bytes = c.bytes;
    info->end_eip = c.eip;
    info->dyn_exit = c.dyn_exit;
    info->exit = c.exit;
    return true;
}

/* ------------------------------------------------------------------ */
/* Public API                                                          */
/* ------------------------------------------------------------------ */

jit_t *jit_create(mem_bus_t *bus, size_t code_bytes)
{
    jit_t *j = calloc(1, sizeof(*j));
    if (!j) return NULL;
    j->bus = bus;
    j->buf_words = code_bytes / 4;
    j->buf = alloc_code(code_bytes, &j->executable);
    j->bucket = calloc(TABLE_SIZE, sizeof(uint32_t));
    j->pool = calloc(MAX_ENTRIES, sizeof(entry_t));
    j->page_head = calloc(MEM_NUM_PAGES, sizeof(uint32_t));
    j->code_bits = calloc(MEM_NUM_PAGES, sizeof(uint64_t));
    j->sl = calloc(MAX_BLOCK_INSNS, sizeof(slowlist_t));
    if (!j->buf || !j->bucket || !j->pool || !j->page_head || !j->code_bits || !j->sl) { jit_destroy(j); return NULL; }
    write_begin(j);
    emit_stubs(j);
    write_end(j, j->buf, j->stub_words);
    j->top = j->buf + j->stub_words;
    j->trace_lo = 1; j->trace_hi = 0;           // tracing off
    mem_set_code_write_cb(bus, on_code_write, j);
    mem_set_map_change_cb(bus, on_map_change, j);
    const char *nm = getenv("BEEMU_NO_INLINE_MORE");
    j->inline_more = !(nm && *nm == '1');
    const char *nv = getenv("BEEMU_NO_INLINE_SIMD");
    j->inline_simd = !(nv && *nv == '1');
    const char *no = getenv("BEEMU_NO_FLAG_OPT");
    j->flag_opt = !(no && *no == '1');
    const char *ns = getenv("BEEMU_NO_SUPERBLOCKS");
    j->superblocks = !(ns && *ns == '1');
    const char *nf = getenv("BEEMU_NO_FASTMEM");
    j->fastmem = !(nf && *nf == '1');
    const char *sv = getenv("BEEMU_STATS");
    j->stats = sv && *sv == '1';
    const char *nj = getenv("BEEMU_NO_JUMP_CACHE");
    j->jump_cache = !(nj && *nj == '1');
    const char *ni = getenv("BEEMU_NO_INLINE_FLAGS");
    j->inline_flags = !(ni && *ni == '1');
    const char *nx = getenv("BEEMU_NO_X87_JIT");
    j->x87_direct = !(nx && *nx == '1');
    const char *nxi = getenv("BEEMU_NO_X87_INLINE");
    j->x87_inline = !(nxi && *nxi == '1');
    const char *na = getenv("BEEMU_NO_INLINE_ALU");
    j->inline_alu = !(na && *na == '1');
    const char *nc = getenv("BEEMU_NO_CHAIN");
    j->chaining = !(nc && *nc == '1');
    return j;
}

void jit_destroy(jit_t *j)
{
    if (!j) return;
    const char *st = getenv("BEEMU_STATS");
    if (st && *st == '1')
        fprintf(stderr, "[jit] %llu blocks translated; code writes invalidated %llu pages (%llu blocks); "
                "flushes: %llu full, %llu other; %llu chain links\n",
                (unsigned long long)j->translated, (unsigned long long)j->inval_pages,
                (unsigned long long)j->inval_blocks, (unsigned long long)j->flush_full,
                (unsigned long long)j->flush_other, (unsigned long long)j->links);
    if (st && *st == '1') {
        fprintf(stderr, "[jit] %llu dispatcher entries; hottest guest addresses:\n", (unsigned long long)j->dispatches);
        for (int r = 0; r < 12; r++) {
            int best = -1;
            for (int k = 0; k < 4096; k++) if (j->hot[k].n && (best < 0 || j->hot[k].n > j->hot[best].n)) best = k;
            if (best < 0) break;
            fprintf(stderr, "    %08X  %u\n", j->hot[best].lin, j->hot[best].n);
            j->hot[best].n = 0;
        }
    }
#if JIT_HOST_ARM64
    if (j->buf) munmap(j->buf, j->buf_words * 4);
#else
    free(j->buf);
#endif
    free(j->bucket);
    free(j->pool);
    free(j->page_head);
    free(j->code_bits);
    free(j->sl);
    for (arena_chunk_t *a = j->arena_head; a; ) {
        arena_chunk_t *next = a->next;
        free(a);
        a = next;
    }
    free(j);
}

// Translation-time assumptions a cached block depends on. MODE_VALID is always set: an empty
// jump-cache entry never matches.
static uint32_t block_mode(const cpu_t *cpu)
{
    return (cpu_code32(cpu) ? 1u : 0u) | (cpu_stack32(cpu) ? 2u : 0u) | (cpu->cpl == 3 ? 4u : 0u) | MODE_VALID |
           (cpu->cpl == 0 || !cpu_pmode(cpu) ? MODE_CPL0 : 0u) |
           (!(cpu->seg[S_DS].base | cpu->seg[S_ES].base | cpu->seg[S_SS].base) ? MODE_FLAT : 0u);
}

bool jit_get_block(jit_t *j, cpu_t *cpu, jit_block_info *out)
{
    // Blocks are cached by physical address, mode, and the CS:EIP they were translated at:
    // a CR3 switch keeps them valid; a page also mapped elsewhere gets its own blocks there.
    if (!cpu->mem) cpu->mem = j->bus;                // code is fetched through the CPU (paging)
    if (!j->n_cpus || j->cpus[0] != cpu) register_cpu(j, cpu);
    uint32_t lin = cpu->seg[S_CS].base + cpu->eip, phys;
    cpu_fetch_phys(cpu, lin, true, &phys);           // #PF if the code page is not mapped
    uint32_t mode = block_mode(cpu);
    entry_t *e = lookup(j, phys, mode, cpu->eip, cpu->seg[S_CS].base);
    if (e) { *out = e->info; return true; }

    jit_block_info info;
    uint32_t pages[2];
    int n_pages;
    if (!translate(j, cpu, lin, phys, &info, pages, &n_pages)) return false;
    // translate() may have flushed the cache, so insert after it returns.
    insert(j, phys, mode, cpu->eip, cpu->seg[S_CS].base, pages, n_pages, &info);
    *out = info;
    return true;
}

// Point a chainable exit's slot at a block body (see finish_chain()).
static void link_slot(jit_t *j, uint32_t *slot, const uint32_t *body)
{
    write_begin(j);
    *slot = a64_enc_b((int32_t)(body - slot));
    write_end(j, slot, 1);
    j->links++;
}

jit_exit_t jit_run(jit_t *j, cpu_t *cpu, uint64_t max_blocks)
{
#if JIT_HOST_ARM64
    typedef uint32_t (*enter_fn)(cpu_t *, const uint32_t *);
    if (!cpu->mem) cpu->mem = j->bus;   // helpers reach memory through the CPU
    if (!j->n_cpus || j->cpus[0] != cpu) register_cpu(j, cpu);
    volatile uint64_t n = 0;
    // The unlinked chain slot the previous block left through, and the state it
    // expects: the next block is linked to it only if nothing else intervened.
    uint32_t *volatile chain_slot = NULL;
    uint32_t chain_lin = 0, chain_mode = 0;
    uint64_t chain_gen = 0;
    cpu->stop = 0;
    cpu->delivering = 0;
    // Faults raised by helpers are delivered and then longjmp here, abandoning
    // the block that was running (see system.h).
    uint32_t retried = 0;            // linear address + 1 of an instruction retranslated after a missing page
    if (setjmp(cpu->fault_jmp)) {
        chain_slot = NULL;
        if (cpu->stop) {
            jit_exit_t x = (jit_exit_t)cpu->stop;
            cpu->stop = 0;
            return x;
        }
        n = n + 1;
    }
    while (n < max_blocks) {
        // Hardware interrupts are taken between blocks.
        if (cpu->intr_line && (cpu->eflags & EFL_IF) && cpu->intr_ack && !cpu->intr_shadow) {
            cpu->halted = false;
            int vec = cpu->intr_ack(cpu->intr_opaque);
            static int trace = -1;
            if (trace < 0) { const char *e = getenv("BEEMU_TRACE_VEC"); trace = e && *e == '1'; }
            if (trace && vec != 0x40 && vec != 0x08)    // debugging aid (timer vectors left out)
                fprintf(stderr, "[vec %02X] at %04X:%08X\n", vec, cpu->seg[S_CS].selector, cpu->eip);
            cpu_interrupt(cpu, vec, cpu->eip, false, false, 0);
        }
        bool held = cpu->intr_shadow && cpu->intr_line;       // MOV SS: just one block, then look again
        cpu->intr_shadow = false;
        if (cpu->exit_request) { cpu->exit_request = false; return JIT_EXIT_REQUEST; }
        if (cpu->halted) return JIT_EXIT_HALT;
        bool tracing = j->trace_lo <= j->trace_hi;
        uint32_t lin = cpu->seg[S_CS].base + cpu->eip, mode = block_mode(cpu);
        jc_entry_t *je = jc_slot(cpu, lin);
        const uint32_t *code = je->body;
        if (je->lin != lin || je->mode != mode) {
            jit_block_info b;
            if (!jit_get_block(j, cpu, &b)) return JIT_EXIT_INVALID;
            code = b.code;
            if (!tracing) *je = (jc_entry_t){ lin, mode, code };
        }
        if (chain_slot && chain_gen == j->flush_gen && !tracing && chain_lin == lin && chain_mode == mode)
            link_slot(j, chain_slot, code);
        chain_slot = NULL;
        j->trace[j->trace_pos++ % JIT_TRACE_LEN] = lin;
        j->dispatches++;
        if (j->stats) {
            uint32_t h = (lin * 2654435761u) >> 20;
            for (int k = 0; k < 16; k++, h = (h + 1) & 4095)   // short probe: a full table must not stall dispatch
                if (!j->hot[h].n || j->hot[h].lin == lin) { j->hot[h].lin = lin; j->hot[h].n++; break; }
        }
        if (lin >= j->trace_lo && lin <= j->trace_hi) {
            uint8_t ib[X86_MAX_INSN_LEN];
            insn_t in;
            char txt[96] = "?";
            uint32_t pa;
            if (cpu_peek_phys(cpu, lin, &pa)) mem_read_block(j->bus, pa, ib, sizeof ib);
            else memset(ib, 0xFF, sizeof ib);
            if (decode_insn(ib, sizeof ib, cpu_code32(cpu), &in)) insn_format(&in, cpu->eip, txt, sizeof txt);
            fprintf(stderr, "%08X  %-34s eax=%08X ebx=%08X ecx=%08X edx=%08X esi=%08X edi=%08X esp=%08X fl=%03X\n",
                    lin, txt, cpu->gpr[0], cpu->gpr[3], cpu->gpr[1], cpu->gpr[2], cpu->gpr[6], cpu->gpr[7],
                    cpu->gpr[4], cpu_calc_flags(cpu) & 0xFFF);
        }
        // Chained exits count against the block budget, so time slices stay the same size.
        uint64_t left = max_blocks - n;
        int32_t budget = tracing || held ? 1 : left > (1u << 30) ? (1 << 30) : (int32_t)left;
        cpu->chain_budget = budget;
        cpu->chain_kicked = 0;
        cpu->chain_from = NULL;
        enter_fn enter;
        memcpy(&enter, &j->stub_enter, sizeof enter);
        jit_exit_t x = (jit_exit_t)enter(cpu, code);
        int32_t used = budget - cpu->chain_budget - cpu->chain_kicked;
        n = n + (uint64_t)(used > 0 ? used : 1);
        if (cpu->chain_from) {
            chain_slot = cpu->chain_from;
            chain_lin = cpu->seg[S_CS].base + cpu->eip;
            chain_mode = block_mode(cpu);
            chain_gen = j->flush_gen;
        }
        if (x == JIT_EXIT_INVALID) {
            // eip is on something the translator could not use. Either its last bytes are on a page that
            // isn't there (raises #PF; once the page is, the cached block is out of date), or it is not
            // an instruction: #UD.
            uint8_t ib[X86_MAX_INSN_LEN];
            insn_t in;
            uint32_t at = cpu->seg[S_CS].base + cpu->eip;
            size_t got = cpu_fetch(cpu, at, ib, sizeof ib, false);
            int len = decode_insn(ib, got, cpu_code32(cpu), &in);
            if (len == 0 && got < sizeof ib) cpu_fetch(cpu, at, ib, sizeof ib, true);
            if (len && in.op != OP_INVALID && retried != at + 1) { retried = at + 1; jit_flush(j); continue; }
            if (cpu->idtr.limit < (cpu_pmode(cpu) ? 8u : 4u) * EXC_UD + 3) return x;    // nothing to handle it
            cpu_fault(cpu, EXC_UD, 0);
        }
        if (x != JIT_EXIT_OK) return x;
    }
    return JIT_EXIT_LIMIT;
#else
    (void)j; (void)cpu; (void)max_blocks;
    return JIT_EXIT_NO_HOST;
#endif
}

uint64_t jit_blocks_translated(const jit_t *j) { return j->translated; }
uint64_t jit_chain_links(const jit_t *j) { return j->links; }
uint64_t jit_dispatches(const jit_t *j) { return j->dispatches; }

void jit_set_single_step(jit_t *j, bool on) { j->single_step = on; jit_flush(j); }
void jit_set_trace(jit_t *j, uint32_t lo, uint32_t hi)
{
    j->trace_lo = lo; j->trace_hi = hi;
    jit_flush(j);       // drop chain links and jump-cache entries so traced blocks go through the dispatcher
}

int jit_recent_blocks(const jit_t *j, uint32_t *out, int max)
{
    int n = j->trace_pos < JIT_TRACE_LEN ? (int)j->trace_pos : JIT_TRACE_LEN;
    if (n > max) n = max;
    for (int i = 0; i < n; i++) out[i] = j->trace[(j->trace_pos - (uint32_t)n + (uint32_t)i) % JIT_TRACE_LEN];
    return n;
}

void jit_set_x87_inline(jit_t *j, bool on) { j->x87_inline = on; jit_flush(j); }

void jit_set_smp(jit_t *j, bool on) { j->pause_yields = on; }
