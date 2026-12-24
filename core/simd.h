// MMX, SSE and SSE2 (opcodes 0F xx with an optional 66/F3/F2 prefix), FXSAVE/FXRSTOR, LDMXCSR/STMXCSR
// and the fences. MMX and SSE belong to the Pentium III; SSE2 needs CPU_PENTIUM_M (cpu_t.model).
//
// Integer operations run on NEON. Floating point runs on the host's FPU with MXCSR's rounding mode and
// is then corrected to x86 rules: NaN choice and sign, MIN/MAX, conversions out of range, DAZ/FTZ, and
// the MXCSR exception flags (DE is found from the operands). An unmasked exception raises #XF.
// RCPPS/RSQRTPS are approximations on real CPUs; here they are correctly rounded.
#ifndef SIMD_H
#define SIMD_H

#include <stdbool.h>
#include <stdint.h>
#include "cpu.h"
#include "decode.h"

// Is this 0F opcode an MMX/SSE/SSE2 one? (Which CPU has it is decided when it runs.)
bool     simd_opcode(uint8_t op);
// Does this CPU model have the instruction? (The rest of the encoding may still be invalid.)
bool     simd_allowed(const cpu_t *c, const insn_t *in);
// Execute one (in->op == OP_SIMD). lin = linear address of the memory operand. Always returns 0:
// an encoding the CPU model lacks raises #UD.
extern uint64_t simd_c_runs;      // how many times simd_exec ran (tests: did the generated code do the work?)
uint32_t simd_exec(cpu_t *c, const insn_t *in, uint32_t lin);

#endif
