# crt_asm.s — Exact Win64 COFF assembly implementations of critical MSVC static helpers
# that use custom register ABIs (e.g., __chkstk).
#
# Assembled with `clang --target=x86_64-pc-windows-msvc -c crt_asm.s`.

.section .text,"xr"

# __chkstk
# Input:  RAX = requested stack allocation size in bytes.
# Effect: Probes every 4 KiB page down from gs:[0x10] (TEB->StackLimit) to RSP - RAX.
# Preserves ALL registers including RAX, R10, R11.
.globl x64port_crt_chkstk
.balign 16
x64port_crt_chkstk:
    subq    $0x10, %rsp
    movq    %r10, (%rsp)
    movq    %r11, 8(%rsp)
    xorl    %r11d, %r11d
    leaq    0x18(%rsp), %r10
    subq    %rax, %r10
    cmovbq  %r11, %r10
    movq    %gs:0x10, %r11
    cmpq    %r11, %r10
    jae     .Lchkstk_done
    andw    $0xf000, %r10w
.Lchkstk_loop:
    leaq    -0x1000(%r11), %r11
    movb    $0, (%r11)
    cmpq    %r11, %r10
    jne     .Lchkstk_loop
.Lchkstk_done:
    movq    (%rsp), %r10
    movq    8(%rsp), %r11
    addq    $0x10, %rsp
    retq

# __security_check_cookie
# Clean no-op in native recompiled port (recompiled C++ manages its own frames).
.globl x64port_crt_security_check_cookie
.balign 16
x64port_crt_security_check_cookie:
    retq

# __dyn_tls_on_demand_init
# Native Win64 PE TLS initializes block 0 automatically on every thread.
.globl x64port_crt_dyn_tls_on_demand_init
.balign 16
x64port_crt_dyn_tls_on_demand_init:
    retq

# _guard_dispatch_icall_nop
# Indirect CFG call dispatcher (`jmp rax`).
.globl x64port_crt_guard_dispatch_icall_nop
.balign 16
x64port_crt_guard_dispatch_icall_nop:
    jmpq    *%rax

# Unimplemented function trap (used only when linked with `--mode=verified_only`).
.globl x64port_unimplemented_trap
.balign 16
x64port_unimplemented_trap:
    int3
    xorl    %eax, %eax
    retq
