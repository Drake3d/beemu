; Boot sector for test_bios, on a machine with 2 CPUs: which loops does the scheduler take for idle ones
; (cpu_spins in core/machine.c)? Three loops do real work without changing an integer register from one
; round to the next; each is timed with RDTSC (host nanoseconds) and the time printed in hex on the debug
; console. Then a real idle loop, with a call and pushes, waits for memory that nobody changes.
bits 16
org 0x7C00
%define ROUNDS 20000
    xor ax, ax
    mov ds, ax
    mov ss, ax
    mov sp, 0x7000
    sti
    mov eax, cr4
    or ax, 0x200                ; OSFXSR: SSE on
    mov cr4, eax
    fninit

    mov si, m_mem               ; counts in memory
    call begin
.mem:
    dec dword [count]
    jnz .mem
    call finish

    fild word [rounds]          ; counts in an x87 register (FNSTSW gives the same AX every round)
    mov si, m_x87
    call begin
.x87:
    fld1
    fsubp st1, st0
    fldz
    fcomp st1
    fnstsw ax
    test ah, 0x40
    jz .x87
    call finish

    cvtsi2ss xmm0, [count2]     ; counts in an SSE register
    movss xmm1, [one]
    xorps xmm2, xmm2
    mov si, m_sse
    call begin
.sse:
    subss xmm0, xmm1
    ucomiss xmm0, xmm2
    jne .sse
    call finish

    mov si, m_idle
    call puts
idle:
    call look
    jz idle
    cli
    hlt
look:
    push eax
    cmp byte [flag], 0
    pop eax
    ret

begin:
    call puts
    rdtsc
    mov [t0], eax
    ret
finish:
    rdtsc
    sub eax, [t0]
    mov cx, 8
    mov dx, 0x402
.digit:
    rol eax, 4
    push ax
    and al, 15
    add al, '0'
    cmp al, '9'
    jbe .out
    add al, 7
.out:
    out dx, al
    pop ax
    loop .digit
    mov al, 10
    out dx, al
    ret
puts:
    mov dx, 0x402
.next:
    lodsb
    test al, al
    jz .end
    out dx, al
    jmp .next
.end:
    ret

m_mem  db 10, 'LOOP mem ', 0
m_x87  db 'LOOP x87 ', 0
m_sse  db 'LOOP sse ', 0
m_idle db 'LOOP idle', 10, 0
rounds dw ROUNDS
flag   db 0
align 4
count  dd ROUNDS
count2 dd ROUNDS
one    dd 1.0
t0     dd 0
times 510 - ($ - $$) db 0
dw 0xAA55
