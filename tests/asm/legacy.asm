; Things a Pentium III has beside the plain integer ISA (32-bit flat mode from the harness, no paging):
; #UD, BCD arithmetic, BOUND, ARPL, LAR/LSL/VERR/VERW, SYSENTER/SYSEXIT, MMX state, FXSAVE/FXRSTOR, MXCSR,
; #XF, #NM and #UD of SSE without CR4.OSFXSR.
bits 32
org 0x10000
%include "check.inc"
%define ABS(x) ((x) - $$ + 0x10000)

%macro FAULTS 3+                        ; vector, length, instruction: must raise it at that eip
    mov dword [vec], 0
    mov dword [skip], %2
%%i: %3
    CHECK dword [vec], %1
    CHECK dword [fault_eip], %%i
%endmacro

start:
    lgdt [gdt_desc]
    jmp 0x08:.cs
.cs:
    mov ax, 0x10
    mov ds, ax
    mov es, ax
    mov ss, ax
    mov esp, 0x90000
    lidt [idt_desc]

    ; ---- #UD ----
    FAULTS 0x106, 2, ud2
    FAULTS 0x106, 3, db 0xF0, 0x89, 0xC8         ; lock mov eax, ecx
    FAULTS 0x106, 3, movaps xmm0, xmm1           ; CR4.OSFXSR clear
    FAULTS 0x106, 2, db 0xDB, 0x08               ; fisttp dword [eax] (SSE3)

    ; ---- BCD ----
%macro BCD 5                            ; instruction, eax, flags in, eax out, CF|AF out
    push dword %3
    mov eax, %2
    popfd
    %1
    pushfd
    pop ebx
    and ebx, 0x11
    CHECK eax, %4
    CHECK ebx, %5
%endmacro
    BCD daa, 0x7D, 0x02, 0x83, 0x10
    BCD daa, 0x9A, 0x02, 0x00, 0x11
    BCD daa, 0x12, 0x13, 0x78, 0x11
    BCD das, 0x2E, 0x02, 0x28, 0x10
    BCD das, 0x03, 0x12, 0xFD, 0x11
    BCD aaa, 0x050B, 0x02, 0x0601, 0x11
    BCD aas, 0x0505, 0x12, 0x030F, 0x11
    mov eax, 0x1137
    aam
    CHECK eax, 0x0505
    aad
    CHECK eax, 0x0037
    FAULTS 0x100, 2, db 0xD4, 0x00               ; aam 0
    stc
    db 0xD6                             ; salc
    CHECK al, 0xFF

    ; ---- BOUND, ARPL, selector queries ----
    mov eax, 5
    bound eax, [bounds]
    mov eax, 11
    FAULTS 0x105, 6, bound eax, [bounds]
    mov ax, 0x10
    mov cx, 0x03
    arpl ax, cx
    setz cl
    CHECK ax, 0x13
    CHECK cl, 1
    mov ecx, 0x08
    lar eax, ecx
    setz bl
    CHECK bl, 1
    CHECK eax, 0x00C09B00
    lsl eax, ecx
    CHECK eax, 0xFFFFFFFF
    mov ecx, 0x100
    lar eax, ecx
    setz bl
    CHECK bl, 0
    mov ax, 0x08
    verw ax
    setz bl
    CHECK bl, 0
    verr ax
    setz bl
    CHECK bl, 1

    ; ---- MMX, SSE, FXSAVE ----
    mov eax, 1
    cpuid
    and edx, 0x03800800
    CHECK edx, 0x03800800               ; SSE FXSR MMX SEP
    mov eax, cr4
    or eax, 0x600                       ; OSFXSR, OSXMMEXCPT
    mov cr4, eax
    fninit
    fld1
    fldpi
    mov dword [tmp], 0x1234
    movd mm3, [tmp]
    paddd mm3, mm3
    fnstenv [env]
    CHECK word [env + 4], 0             ; TOP = 0
    CHECK word [env + 8], 0x0595        ; mm3 special (exponent all ones), R6 and R7 valid, the rest zero
    movups xmm5, [vals]
    mov dword [tmp], 0x3F80             ; round down
    ldmxcsr [tmp]
    fxsave [area]
    CHECK dword [area + 24], 0x3F80
    CHECK dword [area + 28], 0xFFBF
    CHECK byte [area + 4], 0xFF         ; all eight registers in use after an MMX instruction
    CHECK dword [area + 32 + 3 * 16], 0x2468
    CHECK dword [area + 160 + 5 * 16 + 4], 2
    emms
    pxor mm3, mm3
    xorps xmm5, xmm5
    emms
    mov dword [tmp], 0x1F80
    ldmxcsr [tmp]
    fxrstor [area]
    movd eax, mm3
    CHECK eax, 0x2468
    movups [vals + 16], xmm5
    CHECK dword [vals + 28], 4
    stmxcsr [tmp]
    CHECK dword [tmp], 0x3F80
    emms
    FAULTS 0x10D, 7, fxsave [area + 4]           ; not aligned
    mov dword [tmp], 0x10000
    FAULTS 0x10D, 7, ldmxcsr [tmp]               ; reserved bit
    FAULTS 0x10D, 7, movaps xmm0, [vals + 4]
    FAULTS 0x106, 4, paddd xmm0, xmm1            ; SSE2: not on a Pentium III

    ; ---- #XF: unmasked divide by zero, destination unchanged ----
    mov dword [tmp], 0x1D80
    ldmxcsr [tmp]
    movups xmm0, [ones]
    xorps xmm1, xmm1
    FAULTS 0x113, 3, divps xmm0, xmm1
    movups [vals], xmm0
    CHECK dword [vals], 0x3F800000
    stmxcsr [tmp]
    CHECK dword [tmp], 0x1D84

    ; ---- #NM with CR0.TS ----
    mov eax, cr0
    or eax, 8
    mov cr0, eax
    FAULTS 0x107, 3, addps xmm0, xmm1
    FAULTS 0x107, 3, paddb mm0, mm1
    clts

    ; ---- SYSENTER / SYSEXIT ----
    mov ecx, 0x174
    xor edx, edx
    mov eax, 0x08
    wrmsr
    inc ecx
    mov eax, 0x8F000
    wrmsr
    inc ecx
    mov eax, kernel
    wrmsr
    mov edx, user
    mov ecx, 0x8E000
    pushfd
    or dword [esp], 0x3000              ; IOPL 3: CHECK does port I/O
    popfd
    sysexit
user:
    mov ax, cs
    CHECK ax, 0x1B
    mov ax, ss
    CHECK ax, 0x23
    CHECK esp, 0x8E000
    sysenter
kernel:
    mov ax, cs
    CHECK ax, 0x08
    mov ax, ss
    CHECK ax, 0x10
    CHECK esp, 0x8F000
    DONE

; ---- exception handlers: record vector and eip, skip the instruction ----
%macro HANDLER 2                        ; vector, has error code
h%1:
  %if %2
    add esp, 4
  %endif
    push eax
    mov dword [vec], 0x100 + %1
    mov eax, [esp + 4]
    mov [fault_eip], eax
    add eax, [skip]
    mov [esp + 4], eax
    pop eax
    iretd
%endmacro
    HANDLER 0, 0
    HANDLER 5, 0
    HANDLER 6, 0
    HANDLER 7, 0
    HANDLER 13, 1
    HANDLER 19, 0

align 8
gdt:
    dq 0
    DESC 0, 0xFFFFF, 0x9A, 0xC          ; 0x08 ring 0 code
    DESC 0, 0xFFFFF, 0x92, 0xC          ; 0x10 ring 0 data
    DESC 0, 0xFFFFF, 0xFA, 0xC          ; 0x18 ring 3 code
    DESC 0, 0xFFFFF, 0xF2, 0xC          ; 0x20 ring 3 data
gdt_end:
gdt_desc: dw gdt_end - gdt - 1
          dd gdt
idt:
%assign v 0
%rep 20
  %if v == 0 || v == 5 || v == 6 || v == 7 || v == 13 || v == 19
    GATE ABS(h %+ v), 0
  %else
    dq 0
  %endif
  %assign v v + 1
%endrep
idt_end:
idt_desc: dw idt_end - idt - 1
          dd idt
bounds:    dd 5, 10
vec:       dd 0
skip:      dd 0
fault_eip: dd 0
tmp:       dd 0
env:       times 7 dd 0
align 16
vals:      dd 1, 2, 3, 4, 0, 0, 0, 0
ones:      times 4 dd 0x3F800000
area:      times 512 db 0
           times 16 db 0
