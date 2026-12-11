// Pure x86-64 System V AMD64 assembly trampolines for the sysvmatch sandbox RPC server.
// Handles guest invocation, MXCSR enforcement, ARCH_SET_FS TLS switching,
// callee-saved register sentinel verification, and 256-slot mock interception.

.text

// int sysv_set_fs_base(uint64_t fs_base)
// Uses Linux x86-64 SYS_arch_prctl (158), ARCH_SET_FS (0x1002).
.globl sysv_set_fs_base
.p2align 4
sysv_set_fs_base:
    movq %rdi, %rsi
    movl $0x1002, %edi
    movl $158, %eax
    syscall
    ret

// void sysv_mock_common_entry(void)
// Entered via 16-byte per-slot stub: `movl $slot, %r11d; jmp sysv_mock_common_entry`
// On entry: %rsp points to return address in guest; %r11d holds slot_idx.
.globl sysv_mock_common_entry
.p2align 4
sysv_mock_common_entry:
    movq %rsp, g_sb_mock_caller_rsp(%rip)
    movq 0(%rsp), %rax
    movq %rax, g_sb_mock_ret_va(%rip)

    // Switch to private mock stack (avoids touching guest stack)
    leaq g_sb_mock_stack+65536(%rip), %rsp
    subq $384, %rsp

    // Save slot_idx and all SysV argument registers + xmm0..xmm7
    movq %r11, 0(%rsp)
    movq %rdi, 8(%rsp)
    movq %rsi, 16(%rsp)
    movq %rdx, 24(%rsp)
    movq %rcx, 32(%rsp)
    movq %r8,  40(%rsp)
    movq %r9,  48(%rsp)
    movdqu %xmm0, 56(%rsp)
    movdqu %xmm1, 72(%rsp)
    movdqu %xmm2, 88(%rsp)
    movdqu %xmm3, 104(%rsp)
    movdqu %xmm4, 120(%rsp)
    movdqu %xmm5, 136(%rsp)
    movdqu %xmm6, 152(%rsp)
    movdqu %xmm7, 168(%rsp)

    // Copy 16 stack arguments (7th..22nd int args at caller_rsp + 8..+128)
    movq g_sb_mock_caller_rsp(%rip), %r11
    movq 8(%r11),   %rax; movq %rax, 184(%rsp)
    movq 16(%r11),  %rax; movq %rax, 192(%rsp)
    movq 24(%r11),  %rax; movq %rax, 200(%rsp)
    movq 32(%r11),  %rax; movq %rax, 208(%rsp)
    movq 40(%r11),  %rax; movq %rax, 216(%rsp)
    movq 48(%r11),  %rax; movq %rax, 224(%rsp)
    movq 56(%r11),  %rax; movq %rax, 232(%rsp)
    movq 64(%r11),  %rax; movq %rax, 240(%rsp)
    movq 72(%r11),  %rax; movq %rax, 248(%rsp)
    movq 80(%r11),  %rax; movq %rax, 256(%rsp)
    movq 88(%r11),  %rax; movq %rax, 264(%rsp)
    movq 96(%r11),  %rax; movq %rax, 272(%rsp)
    movq 104(%r11), %rax; movq %rax, 280(%rsp)
    movq 112(%r11), %rax; movq %rax, 288(%rsp)
    movq 120(%r11), %rax; movq %rax, 296(%rsp)
    movq 128(%r11), %rax; movq %rax, 304(%rsp)

    // Save guest MXCSR & restore host MXCSR + host FS before calling C++
    stmxcsr 360(%rsp)
    ldmxcsr g_sb_host_mxcsr(%rip)

    movl $158, %eax
    movl $0x1002, %edi
    movq g_sb_host_fs(%rip), %rsi
    syscall

    movq %rsp, %rdi
    call mock_dispatch_cpp

    // Restore guest FS & guest MXCSR before returning to guest
    movl $158, %eax
    movl $0x1002, %edi
    movq g_sb_guest_fs(%rip), %rsi
    syscall

    ldmxcsr 360(%rsp)

    // Zero volatile regs except return regs (rax, rdx, xmm0, xmm1)
    xorl %edi, %edi
    xorl %esi, %esi
    xorl %ecx, %ecx
    xorl %r8d, %r8d
    xorl %r9d, %r9d
    xorl %r10d, %r10d
    xorl %r11d, %r11d
    vzeroupper
    pxor %xmm2, %xmm2
    pxor %xmm3, %xmm3
    pxor %xmm4, %xmm4
    pxor %xmm5, %xmm5
    pxor %xmm6, %xmm6
    pxor %xmm7, %xmm7

    movq 312(%rsp), %rax
    movq 320(%rsp), %rdx
    movdqu 328(%rsp), %xmm0
    movdqu 344(%rsp), %xmm1

    movq g_sb_mock_caller_rsp(%rip), %rsp
    addq $8, %rsp
    jmp *g_sb_mock_ret_va(%rip)

// void sysv_invoke_guest(GuestCallState* st)
.globl sysv_invoke_guest
.p2align 4
sysv_invoke_guest:
    pushq %rbp
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15

    movq %rdi, g_sb_cur_state(%rip)
    movq %rsp, g_sb_host_rsp(%rip)

    // Save host MXCSR and compute guest MXCSR
    stmxcsr g_sb_host_mxcsr(%rip)
    movl g_sb_host_mxcsr(%rip), %eax
    movl %eax, 288(%rdi)
    movl 28(%rdi), %ecx
    notl %ecx
    andl %ecx, %eax
    orl  24(%rdi), %eax
    movl %eax, g_sb_guest_mxcsr(%rip)
    ldmxcsr g_sb_guest_mxcsr(%rip)

    // Switch FS to guest FS (clobbers rcx, r11, rax, rdi, rsi)
    movq 16(%rdi), %rsi
    movq %rsi, g_sb_guest_fs(%rip)
    movl $0x1002, %edi
    movl $158, %eax
    syscall

    // Reload st pointer from g_sb_cur_state
    movq g_sb_cur_state(%rip), %r10
    movq 0(%r10), %rax
    movq %rax, g_sb_target_va(%rip)
    movq 8(%r10), %rsp

    // Load SysV argument registers
    vzeroupper
    movdqu 80(%r10),  %xmm0
    movdqu 96(%r10),  %xmm1
    movdqu 112(%r10), %xmm2
    movdqu 128(%r10), %xmm3
    movdqu 144(%r10), %xmm4
    movdqu 160(%r10), %xmm5
    movdqu 176(%r10), %xmm6
    movdqu 192(%r10), %xmm7
    pxor %xmm8, %xmm8
    pxor %xmm9, %xmm9
    pxor %xmm10, %xmm10
    pxor %xmm11, %xmm11
    pxor %xmm12, %xmm12
    pxor %xmm13, %xmm13
    pxor %xmm14, %xmm14
    pxor %xmm15, %xmm15

    movq 32(%r10), %rdi
    movq 40(%r10), %rsi
    movq 48(%r10), %rdx
    movq 56(%r10), %rcx
    movq 64(%r10), %r8
    movq 72(%r10), %r9

    // Load callee-saved sentinel values
    movabsq $0x1111111122222222, %rbx
    movabsq $0x2222222233333333, %rbp
    movabsq $0x5555555566666666, %r12
    movabsq $0x6666666677777777, %r13
    movabsq $0x7777777788888888, %r14
    movabsq $0x8888888899999999, %r15

    xorl %eax, %eax
    xorl %r10d, %r10d
    xorl %r11d, %r11d

    call *g_sb_target_va(%rip)

    // Capture return values and verify callee-saved GPRs
    movq g_sb_cur_state(%rip), %r10
    movq %rax, 208(%r10)
    movq %rdx, 216(%r10)
    movq %rsp, 224(%r10)
    stmxcsr 232(%r10)
    movdqu %xmm0, 248(%r10)
    movdqu %xmm1, 264(%r10)

    xorl %r8d, %r8d
    movabsq $0x1111111122222222, %r11
    cmpq %r11, %rbx
    je 1f
    orl $1, %r8d
1:  movabsq $0x2222222233333333, %r11
    cmpq %r11, %rbp
    je 2f
    orl $2, %r8d
2:  movabsq $0x5555555566666666, %r11
    cmpq %r11, %r12
    je 3f
    orl $4, %r8d
3:  movabsq $0x6666666677777777, %r11
    cmpq %r11, %r13
    je 4f
    orl $8, %r8d
4:  movabsq $0x7777777788888888, %r11
    cmpq %r11, %r14
    je 5f
    orl $16, %r8d
5:  movabsq $0x8888888899999999, %r11
    cmpq %r11, %r15
    je 6f
    orl $32, %r8d
6:  movl %r8d, 236(%r10)
    movl $1, 240(%r10)

    // Restore host FS & MXCSR & host stack
    movl $158, %eax
    movl $0x1002, %edi
    movq g_sb_host_fs(%rip), %rsi
    syscall

    ldmxcsr g_sb_host_mxcsr(%rip)
    movq g_sb_host_rsp(%rip), %rsp

    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    popq %rbp
    ret
