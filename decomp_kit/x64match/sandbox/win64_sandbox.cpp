// Portable x86-64 Win64-MSVC Single-Address-Space Sandbox Runner (Linux x86-64 native or macOS Rosetta 2).
// Maps target PE sections at exact ImageBase, loads relocated Win64 COFF candidate sections,
// initializes the real PE .tls template from DataDirectory[9], enforces MXCSR FTZ (0x8900),
// tracks exact dirty-page memory write sets via mprotect+SIGBUS/SIGSEGV, intercepts mocked calls with
// argument capture, verifies Win64 ABI stack/callee-saved invariants, and enforces per-call timeouts.

#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <csetjmp>
#include <cerrno>
#include <sys/mman.h>
#include <sys/time.h>
#include <unistd.h>
#ifdef __APPLE__
#include <libkern/OSCacheControl.h>
#elif defined(__linux__)
#include <asm/prctl.h>
#include <sys/syscall.h>
#include <ucontext.h>
#ifndef MAP_ANON
#define MAP_ANON MAP_ANONYMOUS
#endif
static inline void sys_icache_invalidate(void*, size_t) noexcept {}
#else
#error "Unsupported POSIX target for win64_sandbox_v5"
#endif

#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr uint64_t kPageSize       = 0x1000ULL;
constexpr uint64_t kMockStubSize   = 0x10000ULL;     // 64 KiB (256 slots x 16B)
constexpr uint64_t kCoffMaxSize    = 0x01000000ULL;  // 16 MiB
constexpr uint64_t kGuestStackSize = 0x00100000ULL;  // 1 MiB (top/bottom 4KiB guard pages)
constexpr uint64_t kHeapSize       = 0x01000000ULL;  // 16 MiB
constexpr uint64_t kTlsPtrsSize    = kPageSize;
constexpr uint64_t kTlsBlock0Size  = 0x10000ULL;     // 64 KiB

static uint64_t g_mock_stub_base   = 0x000000014F000000ULL;
static uint64_t g_chkstk_stub_va   = 0x000000014F002000ULL;
static uint64_t g_chkstk_data_va   = 0x000000014F00D000ULL;
static uint64_t g_coff_base        = 0x0000000150000000ULL;
static uint64_t g_guest_stack_base = 0x0000000160000000ULL;
static uint64_t g_heap_base        = 0x0000000170000000ULL;
static uint64_t g_tls_ptrs_base    = 0x0000000180000000ULL;
static uint64_t g_tls_block0_base  = 0x0000000180002000ULL;
static std::vector<uint64_t> g_chkstk_rvas;
constexpr uint32_t kMaxMockSlots   = 256;
constexpr uint32_t kMockSlotStride = 16;

constexpr uint64_t kAlignDown(uint64_t x, uint64_t a = kPageSize) noexcept { return x & ~(a - 1ULL); }
constexpr uint64_t kAlignUp(uint64_t x, uint64_t a = kPageSize) noexcept { return (x + a - 1ULL) & ~(a - 1ULL); }

template <typename T>
T ReadLE(const std::vector<uint8_t>& buf, size_t off) noexcept {
    T v{};
    if (off + sizeof(T) <= buf.size()) std::memcpy(&v, buf.data() + off, sizeof(T));
    return v;
}

struct WritableRegion {
    uint64_t base;
    uint64_t size;
};

struct DirtyPage {
    uint64_t page_addr;
    uint8_t  saved[kPageSize];
};

struct alignas(16) GuestCallState {
    uint64_t target_va;               //   0
    uint64_t guest_rsp_init;          //   8 (16-byte aligned; `call` makes entry rsp % 16 == 8)
    uint64_t tls_ptrs_va;             //  16
    uint32_t mxcsr_or_mask;           //  24
    uint32_t mxcsr_clear_mask;        //  28
    uint64_t int_args[4];             //  32 (rcx, rdx, r8, r9)
    uint8_t  xmm_args[4][16];         //  64 (xmm0..xmm3)
    uint64_t out_rax;                 // 128
    uint64_t out_rsp_after;           // 136
    uint32_t out_mxcsr;               // 144
    uint32_t callee_gpr_clobber_mask; // 148 (bit 0..7 = rbx,rbp,rdi,rsi,r12,r13,r14,r15)
    uint32_t callee_xmm_clobber_mask; // 152 (bit 0..9 = xmm6..xmm15)
    uint32_t completed_ok;            // 156
    uint8_t  out_xmm0[16];            // 160
    uint8_t  out_xmm1[16];            // 176
    uint64_t saved_host_gs58;         // 192
    uint32_t saved_host_mxcsr;        // 200
    uint32_t _pad;                    // 204
};

struct alignas(16) MockFrame {
    uint64_t slot_idx;      //   0
    uint64_t rcx;           //   8
    uint64_t rdx;           //  16
    uint64_t r8;            //  24
    uint64_t r9;            //  32
    uint8_t  xmm0[16];      //  40
    uint8_t  xmm1[16];      //  56
    uint8_t  xmm2[16];      //  72
    uint8_t  xmm3[16];      //  88
    uint64_t ret_rax;       // 104
    uint8_t  ret_xmm0[16];  // 112
    uint64_t stack_args[4]; // 128
};

static_assert(offsetof(GuestCallState, target_va) == 0);
static_assert(offsetof(GuestCallState, guest_rsp_init) == 8);
static_assert(offsetof(GuestCallState, tls_ptrs_va) == 16);
static_assert(offsetof(GuestCallState, mxcsr_or_mask) == 24);
static_assert(offsetof(GuestCallState, mxcsr_clear_mask) == 28);
static_assert(offsetof(GuestCallState, int_args) == 32);
static_assert(offsetof(GuestCallState, xmm_args) == 64);
static_assert(offsetof(GuestCallState, out_rax) == 128);
static_assert(offsetof(GuestCallState, out_rsp_after) == 136);
static_assert(offsetof(GuestCallState, out_mxcsr) == 144);
static_assert(offsetof(GuestCallState, callee_gpr_clobber_mask) == 148);
static_assert(offsetof(GuestCallState, callee_xmm_clobber_mask) == 152);
static_assert(offsetof(GuestCallState, completed_ok) == 156);
static_assert(offsetof(GuestCallState, out_xmm0) == 160);
static_assert(offsetof(GuestCallState, out_xmm1) == 176);
static_assert(offsetof(GuestCallState, saved_host_gs58) == 192);
static_assert(offsetof(GuestCallState, saved_host_mxcsr) == 200);

static_assert(offsetof(MockFrame, slot_idx) == 0);
static_assert(offsetof(MockFrame, rcx) == 8);
static_assert(offsetof(MockFrame, rdx) == 16);
static_assert(offsetof(MockFrame, r8) == 24);
static_assert(offsetof(MockFrame, r9) == 32);
static_assert(offsetof(MockFrame, xmm0) == 40);
static_assert(offsetof(MockFrame, xmm1) == 56);
static_assert(offsetof(MockFrame, xmm2) == 72);
static_assert(offsetof(MockFrame, xmm3) == 88);
static_assert(offsetof(MockFrame, ret_rax) == 104);
static_assert(offsetof(MockFrame, ret_xmm0) == 112);
static_assert(offsetof(MockFrame, stack_args) == 128);

struct MockAction {
    uint64_t target_va = 0;
    uint32_t slot_idx = 0;
    bool     patched_text = false;
    uint8_t  saved_bytes[5]{};
    std::vector<uint64_t> ret_rax_seq;
    std::vector<std::array<uint8_t, 16>> ret_xmm0_seq;
    uint32_t call_count = 0;
    uint32_t out_write_mask = 0;
    uint32_t out_write_len = 0;
    std::vector<std::vector<uint8_t>> out_write_seq;
};

struct MockTraceEntry {
    uint64_t target_va;
    uint64_t rcx, rdx, r8, r9;
    std::array<uint64_t, 4> stack_args;
    std::array<uint8_t, 16> xmm0;
    std::array<uint8_t, 16> xmm1;
    std::array<uint8_t, 16> xmm2;
    std::array<uint8_t, 16> xmm3;
    uint64_t caller_rsp = 0;
    std::array<std::vector<uint8_t>, 8> stack_snaps;
};

struct SavedPatch {
    uint64_t va;
    std::vector<uint8_t> orig;
};

static sigjmp_buf g_jmp_buf;
static volatile sig_atomic_t g_in_guest = 0;
static volatile sig_atomic_t g_fault_sig = 0;
static volatile uint64_t g_fault_addr = 0;
static volatile uint64_t g_fault_rip = 0;

static std::vector<WritableRegion> g_writable_regions;
static std::vector<WritableRegion> g_coff_writable_regions;
static std::vector<WritableRegion> g_orig_exec_regions;
static std::vector<WritableRegion> g_readable_regions;
static std::vector<WritableRegion> g_coff_readable_regions;
static bool g_compat_orig_unaligned_sse = false;
static bool g_compat_legacy_low_ro = false;
static constexpr size_t kMaxDirtyPages = 4096;
static DirtyPage g_dirty_pages[kMaxDirtyPages];
static volatile size_t g_dirty_count = 0;
static std::vector<uint64_t> g_extra_predirty_pages;

static std::array<MockAction, kMaxMockSlots> g_mocks;
static std::vector<MockTraceEntry> g_call_trace;
static uint8_t g_altstack_mem[65536];

static uint64_t g_image_base = 0;
static std::vector<uint8_t> g_tls_template_bytes;
static uint64_t g_snap_local_hi = 0;
static size_t g_snap_max_bytes = 0;

}  // namespace

// C-linkage globals referenced directly by the x86-64 assembly trampolines
extern "C" {
uint64_t g_sb_host_gs58 = 0;
uint32_t g_sb_host_mxcsr = 0;
uint32_t g_sb_guest_mxcsr = 0;
uint64_t g_sb_guest_gs58 = 0;
uint64_t g_sb_host_rsp = 0;
uint64_t g_sb_target_va = 0;
GuestCallState* g_sb_cur_state = nullptr;
alignas(16) uint64_t g_sb_xmm_sentinel[2] = {0xA5A55A5AA5A55A5AULL, 0x5A5AA5A55A5AA5A5ULL};
uint64_t g_sb_mock_caller_rsp = 0;
uint64_t g_sb_mock_ret_va = 0;
alignas(64) uint8_t g_sb_mock_stack[65536]{};

void mock_dispatch_cpp(MockFrame* frame) {
    const uint32_t slot = static_cast<uint32_t>(frame->slot_idx);
    if (slot >= kMaxMockSlots) {
        frame->ret_rax = 0;
        std::memset(frame->ret_xmm0, 0, 16);
        return;
    }
    MockAction& act = g_mocks[slot];
    MockTraceEntry te{};
    te.target_va = act.target_va;
    te.rcx = frame->rcx;
    te.rdx = frame->rdx;
    te.r8  = frame->r8;
    te.r9  = frame->r9;
    std::memcpy(te.stack_args.data(), frame->stack_args, sizeof(frame->stack_args));
    std::memcpy(te.xmm0.data(), frame->xmm0, 16);
    std::memcpy(te.xmm1.data(), frame->xmm1, 16);
    std::memcpy(te.xmm2.data(), frame->xmm2, 16);
    std::memcpy(te.xmm3.data(), frame->xmm3, 16);

    te.caller_rsp = g_sb_mock_caller_rsp;
    const uint32_t ci = act.call_count++;
    if (g_snap_max_bytes > 0 || (act.out_write_mask & 0xFFu) != 0u) {
        const uint64_t args8[8] = {
            frame->rcx, frame->rdx, frame->r8, frame->r9,
            frame->stack_args[0], frame->stack_args[1], frame->stack_args[2], frame->stack_args[3]
        };
        if (g_snap_max_bytes > 0) {
            for (size_t a = 0; a < 8; ++a) {
                const uint64_t av = args8[a];
                if (av >= g_guest_stack_base + kPageSize && av < g_snap_local_hi) {
                    const size_t avail_stk = static_cast<size_t>(g_snap_local_hi - av);
                    const size_t slen = std::min<size_t>(g_snap_max_bytes, avail_stk);
                    te.stack_snaps[a].resize(slen);
                    if (slen > 0) {
                        std::memcpy(te.stack_snaps[a].data(), reinterpret_cast<const void*>(av), slen);
                    }
                }
            }
        }
        for (size_t a = 0; a < 8; ++a) {
            if ((act.out_write_mask & (1u << a)) != 0u) {
                const uint64_t av = args8[a];
                const bool in_stk = (av >= g_guest_stack_base + kPageSize && av < g_snap_local_hi);
                uint64_t region_end = 0;
                if (in_stk) {
                    region_end = g_snap_local_hi;
                } else if (!act.out_write_seq.empty()) {
                    for (const auto& wr : g_writable_regions) {
                        if (wr.base <= av && av < wr.base + wr.size) {
                            region_end = wr.base + wr.size;
                            break;
                        }
                    }
                }
                if (region_end > av) {
                    const size_t avail = static_cast<size_t>(region_end - av);
                    if (!act.out_write_seq.empty()) {
                        const auto& pay = act.out_write_seq[std::min<size_t>(ci, act.out_write_seq.size() - 1)];
                        if (!pay.empty() && avail > 0u) {
                            const size_t wlen = std::min<size_t>(pay.size(), avail);
                            std::memcpy(reinterpret_cast<uint8_t*>(av), pay.data(), wlen);
                        }
                    } else if (act.out_write_len > 0u && in_stk) {
                        const size_t wlen = std::min<size_t>(act.out_write_len, avail);
                        uint8_t* dst = reinterpret_cast<uint8_t*>(av);
                        const uint32_t owm_mode = (act.out_write_mask >> 8) & 0x7u;
                        if (owm_mode == 1u) {
                            const uint64_t kOutPtrs[4] = {
                                g_heap_base + 0x18200ULL, g_heap_base + 0x1C200ULL,
                                g_heap_base + 0x14200ULL, g_heap_base + 0x1E200ULL,
                            };
                            size_t off = 0;
                            for (size_t q = 0; off + 8u <= wlen; ++q, off += 8u) {
                                const uint64_t pv = kOutPtrs[(ci + q) & 3u];
                                std::memcpy(dst + off, &pv, 8);
                            }
                            if (off < wlen) {
                                std::memset(dst + off, 0x01, wlen - off);
                            }
                        } else if (owm_mode == 2u) {
                            size_t off = 0;
                            for (size_t q = 0; off + 4u <= wlen; ++q, off += 4u) {
                                const uint32_t cnt = static_cast<uint32_t>(((ci + q) % 3u) + 1u);
                                std::memcpy(dst + off, &cnt, 4);
                            }
                            if (off < wlen) {
                                std::memset(dst + off, 0x01, wlen - off);
                            }
                        } else if (owm_mode == 3u) {
                            if (wlen >= 16u) {
                                for (size_t off = 0; off < wlen; ) {
                                    if (off + 16u <= wlen) {
                                        const uint32_t f0 = static_cast<uint32_t>(1u + (ci & 1u));
                                        const uint32_t f1 = 2u;
                                        const uint64_t f2 = (g_heap_base + 0x18200ULL);
                                        std::memcpy(dst + off, &f0, 4);
                                        std::memcpy(dst + off + 4, &f1, 4);
                                        std::memcpy(dst + off + 8, &f2, 8);
                                        off += 16u;
                                    } else if (off + 4u <= wlen) {
                                        const uint32_t f_rem = 2u;
                                        std::memcpy(dst + off, &f_rem, 4);
                                        off += 4u;
                                    } else {
                                        dst[off++] = 0x01u;
                                    }
                                }
                            } else if (wlen == 8u) {
                                const uint64_t pv = (g_heap_base + 0x18200ULL);
                                std::memcpy(dst, &pv, 8);
                            } else {
                                size_t off = 0;
                                while (off + 4u <= wlen) {
                                    const uint32_t f_rem = 2u;
                                    std::memcpy(dst + off, &f_rem, 4);
                                    off += 4u;
                                }
                                if (off < wlen) {
                                    std::memset(dst + off, 0x01, wlen - off);
                                }
                            }
                        } else if (owm_mode == 4u) {
                            std::memset(dst, 0, wlen);
                        } else if (owm_mode == 5u) {
                            static constexpr uint32_t kOutFloats[4] = {
                                0x3F800000u, 0xBF000000u, 0x40000000u, 0x3E800000u,
                            };
                            size_t off = 0;
                            for (size_t q = 0; off + 4u <= wlen; ++q, off += 4u) {
                                const uint32_t fv = kOutFloats[(ci + q) & 3u];
                                std::memcpy(dst + off, &fv, 4);
                            }
                            if (off < wlen) {
                                std::memset(dst + off, 0x01, wlen - off);
                            }
                        } else {
                            for (size_t k = 0; k < wlen; ++k) {
                                uint8_t v = static_cast<uint8_t>(((ci + 1u) * 0x29u + k * 0x13u + 0x5Au) & 0xFFu);
                                if (v == 0u) v = 0x5Au;
                                dst[k] = v;
                            }
                        }
                    }
                }
            }
        }
    }

    if (g_call_trace.size() < 4096) {
        g_call_trace.push_back(std::move(te));
    }
    if (!act.ret_rax_seq.empty()) {
        frame->ret_rax = act.ret_rax_seq[std::min<size_t>(ci, act.ret_rax_seq.size() - 1)];
    } else {
        frame->ret_rax = 0;
    }
    if (!act.ret_xmm0_seq.empty()) {
        const auto& xv = act.ret_xmm0_seq[std::min<size_t>(ci, act.ret_xmm0_seq.size() - 1)];
        std::memcpy(frame->ret_xmm0, xv.data(), 16);
    } else {
        std::memset(frame->ret_xmm0, 0, 16);
    }
}

void mock_common_entry();
void invoke_win64_trampoline(GuestCallState* st);
}  // extern "C"

// Pure x86-64 assembly trampolines (portable Mach-O underscore vs ELF no-underscore)
#ifdef __APPLE__
#define SB_SYM(s) "_" #s
#else
#define SB_SYM(s) #s
#endif

asm(
    ".text\n"
    ".globl " SB_SYM(mock_common_entry) "\n"
    ".p2align 4\n"
    SB_SYM(mock_common_entry) ":\n"
    "    movq %rsp, " SB_SYM(g_sb_mock_caller_rsp) "(%rip)\n"
    "    movq 0(%rsp), %r11\n"
    "    movq %r11, " SB_SYM(g_sb_mock_ret_va) "(%rip)\n"
    "    leaq " SB_SYM(g_sb_mock_stack) "+65536(%rip), %rsp\n"
    "    subq $384, %rsp\n"
    "    movq %rdi,   368(%rsp)\n"
    "    movq %rsi,   376(%rsp)\n"
    "    movdqu %xmm6,  192(%rsp)\n"
    "    movdqu %xmm7,  208(%rsp)\n"
    "    movdqu %xmm8,  224(%rsp)\n"
    "    movdqu %xmm9,  240(%rsp)\n"
    "    movdqu %xmm10, 256(%rsp)\n"
    "    movdqu %xmm11, 272(%rsp)\n"
    "    movdqu %xmm12, 288(%rsp)\n"
    "    movdqu %xmm13, 304(%rsp)\n"
    "    movdqu %xmm14, 320(%rsp)\n"
    "    movdqu %xmm15, 336(%rsp)\n"
    "    movq %r10,     0(%rsp)\n"
    "    movq %rcx,     8(%rsp)\n"
    "    movq %rdx,    16(%rsp)\n"
    "    movq %r8,     24(%rsp)\n"
    "    movq %r9,     32(%rsp)\n"
    "    movdqu %xmm0, 40(%rsp)\n"
    "    movdqu %xmm1, 56(%rsp)\n"
    "    movdqu %xmm2, 72(%rsp)\n"
    "    movdqu %xmm3, 88(%rsp)\n"
    "    movq " SB_SYM(g_sb_mock_caller_rsp) "(%rip), %r11\n"
    "    movq 40(%r11), %rax\n"
    "    movq %rax,   128(%rsp)\n"
    "    movq 48(%r11), %rax\n"
    "    movq %rax,   136(%rsp)\n"
    "    movq 56(%r11), %rax\n"
    "    movq %rax,   144(%rsp)\n"
    "    movq 64(%r11), %rax\n"
    "    movq %rax,   152(%rsp)\n"
    "    movq " SB_SYM(g_sb_host_gs58) "(%rip), %rax\n"
    "    movq %rax, %gs:0x58\n"
    "    stmxcsr 352(%rsp)\n"
    "    ldmxcsr " SB_SYM(g_sb_host_mxcsr) "(%rip)\n"
    "    movq %rsp, %rdi\n"
    "    call " SB_SYM(mock_dispatch_cpp) "\n"
    "    ldmxcsr 352(%rsp)\n"
    "    movq " SB_SYM(g_sb_guest_gs58) "(%rip), %rax\n"
    "    movq %rax, %gs:0x58\n"
    "    xorl %ecx, %ecx\n"
    "    xorl %edx, %edx\n"
    "    xorl %r8d, %r8d\n"
    "    xorl %r9d, %r9d\n"
    "    xorl %r10d, %r10d\n"
    "    xorl %r11d, %r11d\n"
#ifdef __linux__
    "    vzeroupper\n"
#endif
    "    pxor %xmm1, %xmm1\n"
    "    pxor %xmm2, %xmm2\n"
    "    pxor %xmm3, %xmm3\n"
    "    pxor %xmm4, %xmm4\n"
    "    pxor %xmm5, %xmm5\n"
    "    movq   104(%rsp), %rax\n"
    "    movdqu 112(%rsp), %xmm0\n"
    "    movdqu 192(%rsp), %xmm6\n"
    "    movdqu 208(%rsp), %xmm7\n"
    "    movdqu 224(%rsp), %xmm8\n"
    "    movdqu 240(%rsp), %xmm9\n"
    "    movdqu 256(%rsp), %xmm10\n"
    "    movdqu 272(%rsp), %xmm11\n"
    "    movdqu 288(%rsp), %xmm12\n"
    "    movdqu 304(%rsp), %xmm13\n"
    "    movdqu 320(%rsp), %xmm14\n"
    "    movdqu 336(%rsp), %xmm15\n"
    "    movq   368(%rsp), %rdi\n"
    "    movq   376(%rsp), %rsi\n"
    "    movq " SB_SYM(g_sb_mock_caller_rsp) "(%rip), %rsp\n"
    "    movq $0, 0(%rsp)\n"
    "    addq $8, %rsp\n"
    "    jmp *" SB_SYM(g_sb_mock_ret_va) "(%rip)\n"
);

asm(
    ".text\n"
    ".globl " SB_SYM(invoke_win64_trampoline) "\n"
    ".p2align 4\n"
    SB_SYM(invoke_win64_trampoline) ":\n"
    "    pushq %rbp\n"
    "    pushq %rbx\n"
    "    pushq %r12\n"
    "    pushq %r13\n"
    "    pushq %r14\n"
    "    pushq %r15\n"
    "    movq %rdi, " SB_SYM(g_sb_cur_state) "(%rip)\n"
    "    movq %rsp, " SB_SYM(g_sb_host_rsp) "(%rip)\n"
    "    movq %gs:0x58, %rax\n"
    "    movq %rax, " SB_SYM(g_sb_host_gs58) "(%rip)\n"
    "    movq %rax, 192(%rdi)\n"
    "    stmxcsr " SB_SYM(g_sb_host_mxcsr) "(%rip)\n"
    "    movl " SB_SYM(g_sb_host_mxcsr) "(%rip), %eax\n"
    "    movl %eax, 200(%rdi)\n"
    "    movl 28(%rdi), %ecx\n"
    "    notl %ecx\n"
    "    andl %ecx, %eax\n"
    "    orl  24(%rdi), %eax\n"
    "    movl %eax, " SB_SYM(g_sb_guest_mxcsr) "(%rip)\n"
    "    ldmxcsr " SB_SYM(g_sb_guest_mxcsr) "(%rip)\n"
    "    movq 16(%rdi), %rax\n"
    "    movq %rax, " SB_SYM(g_sb_guest_gs58) "(%rip)\n"
    "    movq %rax, %gs:0x58\n"
    "    movq  0(%rdi), %rax\n"
    "    movq  %rax, " SB_SYM(g_sb_target_va) "(%rip)\n"
    "    movq  8(%rdi), %rsp\n"
    "    movq 32(%rdi), %rcx\n"
    "    movq 40(%rdi), %rdx\n"
    "    movq 48(%rdi), %r8\n"
    "    movq 56(%rdi), %r9\n"
#ifdef __linux__
    "    vzeroupper\n"
#endif
    "    movdqu  64(%rdi), %xmm0\n"
    "    movdqu  80(%rdi), %xmm1\n"
    "    movdqu  96(%rdi), %xmm2\n"
    "    movdqu 112(%rdi), %xmm3\n"
    "    pxor %xmm4, %xmm4\n"
    "    pxor %xmm5, %xmm5\n"
    "    movdqa " SB_SYM(g_sb_xmm_sentinel) "(%rip), %xmm6\n"
    "    movdqa %xmm6, %xmm7\n"
    "    movdqa %xmm6, %xmm8\n"
    "    movdqa %xmm6, %xmm9\n"
    "    movdqa %xmm6, %xmm10\n"
    "    movdqa %xmm6, %xmm11\n"
    "    movdqa %xmm6, %xmm12\n"
    "    movdqa %xmm6, %xmm13\n"
    "    movdqa %xmm6, %xmm14\n"
    "    movdqa %xmm6, %xmm15\n"
    "    movabsq $0x1111111122222222, %rbx\n"
    "    movabsq $0x2222222233333333, %rbp\n"
    "    movabsq $0x3333333344444444, %rdi\n"
    "    movabsq $0x4444444455555555, %rsi\n"
    "    movabsq $0x5555555566666666, %r12\n"
    "    movabsq $0x6666666677777777, %r13\n"
    "    movabsq $0x7777777788888888, %r14\n"
    "    movabsq $0x8888888899999999, %r15\n"
    "    xorl %eax, %eax\n"
    "    xorl %r10d, %r10d\n"
    "    xorl %r11d, %r11d\n"
    "    call *" SB_SYM(g_sb_target_va) "(%rip)\n"
    "    movq " SB_SYM(g_sb_cur_state) "(%rip), %r10\n"
    "    movq %rax, 128(%r10)\n"
    "    movq %rsp, 136(%r10)\n"
    "    stmxcsr 144(%r10)\n"
    "    movdqu %xmm0, 160(%r10)\n"
    "    movdqu %xmm1, 176(%r10)\n"
    "    xorl %r8d, %r8d\n"
    "    movabsq $0x1111111122222222, %r11\n"
    "    cmpq %r11, %rbx\n"
    "    je 1f\n"
    "    orl $1, %r8d\n"
    "1:  movabsq $0x2222222233333333, %r11\n"
    "    cmpq %r11, %rbp\n"
    "    je 2f\n"
    "    orl $2, %r8d\n"
    "2:  movabsq $0x3333333344444444, %r11\n"
    "    cmpq %r11, %rdi\n"
    "    je 3f\n"
    "    orl $4, %r8d\n"
    "3:  movabsq $0x4444444455555555, %r11\n"
    "    cmpq %r11, %rsi\n"
    "    je 4f\n"
    "    orl $8, %r8d\n"
    "4:  movabsq $0x5555555566666666, %r11\n"
    "    cmpq %r11, %r12\n"
    "    je 5f\n"
    "    orl $16, %r8d\n"
    "5:  movabsq $0x6666666677777777, %r11\n"
    "    cmpq %r11, %r13\n"
    "    je 6f\n"
    "    orl $32, %r8d\n"
    "6:  movabsq $0x7777777788888888, %r11\n"
    "    cmpq %r11, %r14\n"
    "    je 7f\n"
    "    orl $64, %r8d\n"
    "7:  movabsq $0x8888888899999999, %r11\n"
    "    cmpq %r11, %r15\n"
    "    je 8f\n"
    "    orl $128, %r8d\n"
    "8:  movl %r8d, 148(%r10)\n"
    "    xorl %r9d, %r9d\n"
    "    movdqa " SB_SYM(g_sb_xmm_sentinel) "(%rip), %xmm4\n"
    "    movdqa %xmm6, %xmm5; pcmpeqb %xmm4, %xmm5; pmovmskb %xmm5, %eax; cmpl $0xFFFF, %eax; je 10f; orl $1, %r9d\n"
    "10: movdqa %xmm7, %xmm5; pcmpeqb %xmm4, %xmm5; pmovmskb %xmm5, %eax; cmpl $0xFFFF, %eax; je 11f; orl $2, %r9d\n"
    "11: movdqa %xmm8, %xmm5; pcmpeqb %xmm4, %xmm5; pmovmskb %xmm5, %eax; cmpl $0xFFFF, %eax; je 12f; orl $4, %r9d\n"
    "12: movdqa %xmm9, %xmm5; pcmpeqb %xmm4, %xmm5; pmovmskb %xmm5, %eax; cmpl $0xFFFF, %eax; je 13f; orl $8, %r9d\n"
    "13: movdqa %xmm10, %xmm5; pcmpeqb %xmm4, %xmm5; pmovmskb %xmm5, %eax; cmpl $0xFFFF, %eax; je 14f; orl $16, %r9d\n"
    "14: movdqa %xmm11, %xmm5; pcmpeqb %xmm4, %xmm5; pmovmskb %xmm5, %eax; cmpl $0xFFFF, %eax; je 15f; orl $32, %r9d\n"
    "15: movdqa %xmm12, %xmm5; pcmpeqb %xmm4, %xmm5; pmovmskb %xmm5, %eax; cmpl $0xFFFF, %eax; je 16f; orl $64, %r9d\n"
    "16: movdqa %xmm13, %xmm5; pcmpeqb %xmm4, %xmm5; pmovmskb %xmm5, %eax; cmpl $0xFFFF, %eax; je 17f; orl $128, %r9d\n"
    "17: movdqa %xmm14, %xmm5; pcmpeqb %xmm4, %xmm5; pmovmskb %xmm5, %eax; cmpl $0xFFFF, %eax; je 18f; orl $256, %r9d\n"
    "18: movdqa %xmm15, %xmm5; pcmpeqb %xmm4, %xmm5; pmovmskb %xmm5, %eax; cmpl $0xFFFF, %eax; je 19f; orl $512, %r9d\n"
    "19: movl %r9d, 152(%r10)\n"
    "    movl $1, 156(%r10)\n"
    "    movq " SB_SYM(g_sb_host_gs58) "(%rip), %rax\n"
    "    movq %rax, %gs:0x58\n"
    "    ldmxcsr " SB_SYM(g_sb_host_mxcsr) "(%rip)\n"
    "    movq " SB_SYM(g_sb_host_rsp) "(%rip), %rsp\n"
    "    popq %r15\n"
    "    popq %r14\n"
    "    popq %r13\n"
    "    popq %r12\n"
    "    popq %rbx\n"
    "    popq %rbp\n"
    "    ret\n"
);

namespace {

bool IsInWritableRegion(uint64_t page_addr) noexcept {
    for (const auto& r : g_writable_regions) {
        if (page_addr >= r.base && page_addr + kPageSize <= r.base + r.size) return true;
    }
    for (const auto& r : g_coff_writable_regions) {
        if (page_addr >= r.base && page_addr + kPageSize <= r.base + r.size) return true;
    }
    return false;
}

bool IsAlreadyDirty(uint64_t page_addr) noexcept {
    const size_t n = g_dirty_count;
    for (size_t i = 0; i < n; ++i) {
        if (g_dirty_pages[i].page_addr == page_addr) return true;
    }
    return false;
}

bool IsInOrigExecRange(uint64_t va, size_t len) noexcept {
    for (const auto& r : g_orig_exec_regions) {
        if (va >= r.base && va + len <= r.base + r.size) return true;
    }
    return false;
}

#ifdef __APPLE__
void PreDirtyPage(uint64_t page_va) noexcept {
    page_va = kAlignDown(page_va);
    if (!IsInWritableRegion(page_va) || IsAlreadyDirty(page_va) || g_dirty_count >= kMaxDirtyPages) {
        return;
    }
    const size_t idx = g_dirty_count;
    g_dirty_pages[idx].page_addr = page_va;
    std::memcpy(g_dirty_pages[idx].saved, reinterpret_cast<const void*>(page_va), kPageSize);
    g_dirty_count = idx + 1;
    mprotect(reinterpret_cast<void*>(page_va), kPageSize, PROT_READ | PROT_WRITE);
}

void PreDirtyNeighborhood(uint64_t va, int lo_pages = -1, int hi_pages = 2) noexcept {
    const uint64_t base = kAlignDown(va);
    for (int d = lo_pages; d <= hi_pages; ++d) {
        const int64_t pg = static_cast<int64_t>(base) + static_cast<int64_t>(d) * static_cast<int64_t>(kPageSize);
        if (pg > 0) {
            PreDirtyPage(static_cast<uint64_t>(pg));
        }
    }
}
#endif

void RestoreHostRuntimeState() noexcept {
    asm volatile("movq %0, %%gs:0x58" : : "r"(g_sb_host_gs58) : "memory");
    uint32_t m = g_sb_host_mxcsr;
    asm volatile("ldmxcsr %0" : : "m"(m));
}

#ifdef __linux__
bool IsInOrigExecRegion(uint64_t va, uint64_t* region_end_out) noexcept {
    for (const auto& r : g_orig_exec_regions) {
        if (va >= r.base && va < r.base + r.size) {
            if (region_end_out) *region_end_out = r.base + r.size;
            return true;
        }
    }
    return false;
}

bool IsInReadableRegion(uint64_t page_addr) noexcept {
    if (g_compat_legacy_low_ro && page_addr >= 0x104000000ULL && page_addr + kPageSize <= 0x110000000ULL) {
        return true;
    }
    for (const auto& r : g_readable_regions) {
        if (page_addr >= r.base && page_addr + kPageSize <= r.base + r.size) return true;
    }
    for (const auto& r : g_coff_readable_regions) {
        if (page_addr >= r.base && page_addr + kPageSize <= r.base + r.size) return true;
    }
    return false;
}

bool IsInGuestStackPage(uint64_t page_addr) noexcept {
    const uint64_t lo = g_guest_stack_base + kPageSize;
    const uint64_t hi = g_guest_stack_base + kGuestStackSize - kPageSize;
    return page_addr >= lo && page_addr + kPageSize <= hi;
}

bool EnsureWritableAndDirty(uint64_t page_va) noexcept {
    if (IsInGuestStackPage(page_va)) return true;
    if (!IsInWritableRegion(page_va)) return false;
    if (IsAlreadyDirty(page_va)) return true;
    if (g_dirty_count >= kMaxDirtyPages) return false;
    const size_t idx = g_dirty_count;
    g_dirty_pages[idx].page_addr = page_va;
    std::memcpy(g_dirty_pages[idx].saved, reinterpret_cast<const void*>(page_va), kPageSize);
    g_dirty_count = idx + 1;
    return mprotect(reinterpret_cast<void*>(page_va), kPageSize, PROT_READ | PROT_WRITE) == 0;
}

bool TryEmulateOrigUnalignedSseMove(ucontext_t* uc, uint64_t rip, uint64_t exec_end) noexcept {
    static_assert(offsetof(struct _libc_fpstate, _xmm) == 160, "Unexpected _xmm offset");
    static_assert(offsetof(struct _xstate, xstate_hdr) == 512, "Unexpected xstate_hdr offset");
    static_assert(offsetof(struct _xstate, ymmh) == 576, "Unexpected ymmh offset");

    const uint8_t* code = reinterpret_cast<const uint8_t*>(rip);
    const size_t max_len = std::min<size_t>(15u, static_cast<size_t>(exec_end - rip));
    size_t pos = 0;

    while (pos < max_len) {
        const uint8_t pfx = code[pos];
        if (pfx == 0x26u || pfx == 0x2Eu || pfx == 0x36u || pfx == 0x3Eu) {
            ++pos;
            continue;
        }
        if (pfx == 0x64u || pfx == 0x65u || pfx == 0x67u || pfx == 0xF0u || pfx == 0xF2u || pfx == 0xF3u) {
            return false;
        }
        break;
    }

    bool is_vex = false;
    bool has_66 = false;
    uint8_t r = 0, x = 0, b = 0, L = 0, pp = 0;
    if (pos < max_len && code[pos] == 0xC5u) {
        is_vex = true;
        if (pos + 1u >= max_len) return false;
        const uint8_t v1 = code[pos + 1u];
        pos += 2u;
        r = static_cast<uint8_t>((~v1 >> 7) & 1u);
        L = static_cast<uint8_t>((v1 >> 2) & 1u);
        pp = static_cast<uint8_t>(v1 & 3u);
    } else if (pos < max_len && code[pos] == 0xC4u) {
        is_vex = true;
        if (pos + 2u >= max_len) return false;
        const uint8_t v1 = code[pos + 1u];
        const uint8_t v2 = code[pos + 2u];
        pos += 3u;
        if ((v1 & 0x1Fu) != 1u) return false;
        r = static_cast<uint8_t>((~v1 >> 7) & 1u);
        x = static_cast<uint8_t>((~v1 >> 6) & 1u);
        b = static_cast<uint8_t>((~v1 >> 5) & 1u);
        L = static_cast<uint8_t>((v2 >> 2) & 1u);
        pp = static_cast<uint8_t>(v2 & 3u);
    } else {
        if (pos < max_len && code[pos] == 0x66u) {
            has_66 = true;
            ++pos;
        }
        if (pos < max_len && (code[pos] & 0xF0u) == 0x40u) {
            const uint8_t rex = code[pos++];
            r = static_cast<uint8_t>((rex >> 2) & 1u);
            x = static_cast<uint8_t>((rex >> 1) & 1u);
            b = static_cast<uint8_t>(rex & 1u);
        }
        if (pos >= max_len || code[pos] != 0x0Fu) return false;
        ++pos;
        pp = has_66 ? 1u : 0u;
    }

    if (pos >= max_len) return false;
    const uint8_t op = code[pos++];
    bool is_store = false;
    if (op == 0x28u) {
        if (pp > 1u) return false;
        is_store = false;
    } else if (op == 0x29u || op == 0x2Bu) {
        if (pp > 1u) return false;
        is_store = true;
    } else if (op == 0x6Fu) {
        if (pp != 1u) return false;
        is_store = false;
    } else if (op == 0x7Fu || op == 0xE7u) {
        if (pp != 1u) return false;
        is_store = true;
    } else {
        return false;
    }

    const uint64_t width = (is_vex && L != 0u) ? 32ULL : 16ULL;
    if (pos >= max_len) return false;
    const uint8_t modrm = code[pos++];
    const uint8_t mod = static_cast<uint8_t>((modrm >> 6) & 3u);
    if (mod == 3u) return false;
    const uint8_t reg = static_cast<uint8_t>((r << 3) | ((modrm >> 3) & 7u));
    const uint8_t rm_lo = static_cast<uint8_t>(modrm & 7u);

    static constexpr int kGprMap[16] = {
        REG_RAX, REG_RCX, REG_RDX, REG_RBX, REG_RSP, REG_RBP, REG_RSI, REG_RDI,
        REG_R8,  REG_R9,  REG_R10, REG_R11, REG_R12, REG_R13, REG_R14, REG_R15,
    };

    uint64_t base_val = 0;
    uint64_t idx_val = 0;
    uint64_t scale = 1;
    bool use_rip = false;
    bool has_disp32 = false;

    if (rm_lo == 4u) {
        if (pos >= max_len) return false;
        const uint8_t sib = code[pos++];
        scale = 1ULL << ((sib >> 6) & 3u);
        const uint8_t idx_reg = static_cast<uint8_t>((x << 3) | ((sib >> 3) & 7u));
        const uint8_t base_lo = static_cast<uint8_t>(sib & 7u);
        const uint8_t base_reg = static_cast<uint8_t>((b << 3) | base_lo);
        if (idx_reg != 4u) {
            idx_val = static_cast<uint64_t>(uc->uc_mcontext.gregs[kGprMap[idx_reg]]);
        }
        if (mod == 0u && base_lo == 5u) {
            has_disp32 = true;
        } else {
            base_val = static_cast<uint64_t>(uc->uc_mcontext.gregs[kGprMap[base_reg]]);
        }
    } else if (mod == 0u && rm_lo == 5u) {
        use_rip = true;
        has_disp32 = true;
    } else {
        const uint8_t base_reg = static_cast<uint8_t>((b << 3) | rm_lo);
        base_val = static_cast<uint64_t>(uc->uc_mcontext.gregs[kGprMap[base_reg]]);
    }

    int64_t disp = 0;
    if (mod == 1u) {
        if (pos + 1u > max_len) return false;
        disp = static_cast<int64_t>(static_cast<int8_t>(code[pos]));
        pos += 1u;
    } else if (mod == 2u || has_disp32) {
        if (pos + 4u > max_len) return false;
        int32_t d32 = 0;
        std::memcpy(&d32, code + pos, 4);
        disp = static_cast<int64_t>(d32);
        pos += 4u;
    }

    const uint64_t next_rip = rip + pos;
    const uint64_t ea = use_rip
        ? (next_rip + static_cast<uint64_t>(disp))
        : (base_val + idx_val * scale + static_cast<uint64_t>(disp));
    if ((ea & (width - 1ULL)) == 0ULL) return false;
    if (ea + width < ea) return false;

    const uint64_t p0 = kAlignDown(ea);
    const uint64_t p1 = kAlignDown(ea + width - 1ULL);

    if (is_store) {
        if (!(IsInWritableRegion(p0) || IsInGuestStackPage(p0))) return false;
        if (p1 != p0 && !(IsInWritableRegion(p1) || IsInGuestStackPage(p1))) return false;
        if (!EnsureWritableAndDirty(p0)) return false;
        if (p1 != p0 && !EnsureWritableAndDirty(p1)) return false;
    } else {
        if (!IsInReadableRegion(p0)) return false;
        if (p1 != p0 && !IsInReadableRegion(p1)) return false;
    }

    if (!uc->uc_mcontext.fpregs) return false;
    uint8_t* fp = reinterpret_cast<uint8_t*>(uc->uc_mcontext.fpregs);
    uint8_t* xmm_ptr = fp + 160u + static_cast<size_t>(reg) * 16u;

    uint32_t magic1 = 0;
    uint32_t ext_sz = 0;
    uint64_t xfeatures = 0;
    std::memcpy(&magic1, fp + 464u, 4);
    std::memcpy(&ext_sz, fp + 468u, 4);
    std::memcpy(&xfeatures, fp + 472u, 8);
    const bool has_ymmh = (magic1 == 0x46505853u) && (ext_sz >= 832u) && ((xfeatures & 4ULL) != 0ULL);
    uint64_t xstate_bv = 0;
    if (has_ymmh) {
        std::memcpy(&xstate_bv, fp + 512u, 8);
    }
    uint8_t* ymmh_ptr = fp + 576u + static_cast<size_t>(reg) * 16u;

    if (is_store) {
        if (width == 32ULL && !has_ymmh) return false;
        std::memcpy(reinterpret_cast<void*>(ea), xmm_ptr, 16);
        if (width == 32ULL) {
            if ((xstate_bv & 4ULL) != 0ULL) {
                std::memcpy(reinterpret_cast<void*>(ea + 16ULL), ymmh_ptr, 16);
            } else {
                std::memset(reinterpret_cast<void*>(ea + 16ULL), 0, 16);
            }
        }
    } else {
        if (width == 32ULL && !has_ymmh) return false;
        std::memcpy(xmm_ptr, reinterpret_cast<const void*>(ea), 16);
        if (is_vex && has_ymmh) {
            if (width == 32ULL) {
                std::memcpy(ymmh_ptr, reinterpret_cast<const void*>(ea + 16ULL), 16);
                xstate_bv |= 6ULL;
            } else {
                std::memset(ymmh_ptr, 0, 16);
                xstate_bv |= 2ULL;
            }
            std::memcpy(fp + 512u, &xstate_bv, 8);
        }
    }

    uc->uc_mcontext.gregs[REG_RIP] = static_cast<greg_t>(next_rip);
    return true;
}
#endif

void SandboxSignalHandler(int sig, siginfo_t* info, void* uctx) {
    if (!g_in_guest) {
        _exit(128 + sig);
    }
    if (sig == SIGSEGV || sig == SIGBUS) {
#ifdef __linux__
        if (sig == SIGSEGV && g_compat_orig_unaligned_sse && info && info->si_code == SI_KERNEL && uctx) {
            auto* uc = reinterpret_cast<ucontext_t*>(uctx);
            const uint64_t rip = static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_RIP]);
            uint64_t exec_end = 0;
            if (IsInOrigExecRegion(rip, &exec_end) && TryEmulateOrigUnalignedSseMove(uc, rip, exec_end)) {
                return;
            }
        }
#endif
        const uint64_t fault_va = reinterpret_cast<uint64_t>(info->si_addr);
        const uint64_t page_va = kAlignDown(fault_va);
        if (IsInWritableRegion(page_va) && !IsAlreadyDirty(page_va) && g_dirty_count < kMaxDirtyPages) {
            const size_t idx = g_dirty_count;
            g_dirty_pages[idx].page_addr = page_va;
            std::memcpy(g_dirty_pages[idx].saved, reinterpret_cast<const void*>(page_va), kPageSize);
            g_dirty_count = idx + 1;
            if (mprotect(reinterpret_cast<void*>(page_va), kPageSize, PROT_READ | PROT_WRITE) == 0) {
                return;
            }
        }
        g_fault_addr = fault_va;
    } else {
        g_fault_addr = 0;
    }
    if (uctx) {
        auto* uc = reinterpret_cast<ucontext_t*>(uctx);
#ifdef __APPLE__
        g_fault_rip = static_cast<uint64_t>(uc->uc_mcontext->__ss.__rip);
#elif defined(__linux__)
        g_fault_rip = static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_RIP]);
#endif
    } else {
        g_fault_rip = 0;
    }
    g_fault_sig = sig;
    g_in_guest = 0;
    RestoreHostRuntimeState();
    siglongjmp(g_jmp_buf, 1);
}

void InstallSignalHandlers() {
    stack_t ss{};
    ss.ss_sp = g_altstack_mem;
    ss.ss_size = sizeof(g_altstack_mem);
    ss.ss_flags = 0;
    sigaltstack(&ss, nullptr);

    struct sigaction sa{};
    sa.sa_sigaction = SandboxSignalHandler;
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGSEGV, &sa, nullptr);
    sigaction(SIGBUS, &sa, nullptr);
    sigaction(SIGILL, &sa, nullptr);
    sigaction(SIGFPE, &sa, nullptr);
    sigaction(SIGTRAP, &sa, nullptr);
    sigaction(SIGALRM, &sa, nullptr);
}

void ArmTimeoutMs(uint32_t ms) {
    struct itimerval it{};
    if (ms > 0) {
        it.it_value.tv_sec = ms / 1000;
        it.it_value.tv_usec = static_cast<suseconds_t>((ms % 1000) * 1000);
    }
    setitimer(ITIMER_REAL, &it, nullptr);
}

void* MapFixed(uint64_t va, uint64_t size, int prot) {
    void* p = mmap(reinterpret_cast<void*>(va), size, prot, MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0);
    if (p == MAP_FAILED) {
        std::fprintf(stderr, "FATAL: mmap(0x%llx, 0x%llx) failed: %s\n",
                     static_cast<unsigned long long>(va), static_cast<unsigned long long>(size), std::strerror(errno));
        std::exit(2);
    }
    return p;
}

void LoadPEImage(const std::string& exe_path) {
    std::ifstream f(exe_path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::fprintf(stderr, "FATAL: cannot open %s\n", exe_path.c_str());
        std::exit(2);
    }
    const size_t fsz = static_cast<size_t>(f.tellg());
    std::vector<uint8_t> raw(fsz);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(fsz));

    const uint32_t pe_off = ReadLE<uint32_t>(raw, 0x3C);
    const uint16_t num_sec = ReadLE<uint16_t>(raw, pe_off + 6);
    const uint16_t opt_sz = ReadLE<uint16_t>(raw, pe_off + 20);
    const uint64_t img_base = ReadLE<uint64_t>(raw, pe_off + 24 + 24);
    const uint32_t size_of_image = ReadLE<uint32_t>(raw, pe_off + 24 + 56);
    const uint32_t hdr_sz = ReadLE<uint32_t>(raw, pe_off + 24 + 60);
    g_image_base = img_base;
    const uint64_t pe_end_va = img_base + kAlignUp(size_of_image);
    const bool overlaps_default = !(pe_end_va <= 0x000000014F000000ULL || img_base >= 0x0000000181000000ULL);
    if (overlaps_default) {
        const uint64_t sb_base = kAlignUp(pe_end_va + 0x01000000ULL, 0x10000000ULL);
        g_mock_stub_base   = sb_base;
        g_chkstk_stub_va   = sb_base + 0x2000ULL;
        g_chkstk_data_va   = sb_base + 0xD000ULL;
        g_coff_base        = sb_base + 0x01000000ULL;
        g_guest_stack_base = sb_base + 0x10000000ULL;
        g_heap_base        = sb_base + 0x20000000ULL;
        g_tls_ptrs_base    = sb_base + 0x30000000ULL;
        g_tls_block0_base  = sb_base + 0x30002000ULL;
    }

    // Map PE header page read-only
    const uint64_t hdr_map_sz = kAlignUp(hdr_sz);
    void* hdr_p = MapFixed(img_base, hdr_map_sz, PROT_READ | PROT_WRITE);
    std::memcpy(hdr_p, raw.data(), std::min<size_t>(hdr_sz, raw.size()));
    mprotect(hdr_p, hdr_map_sz, PROT_READ);
    g_readable_regions.push_back(WritableRegion{img_base, hdr_map_sz});

    const size_t sec_tbl = pe_off + 24 + opt_sz;
    struct SecRec {
        std::string name;
        uint32_t vaddr, vsize, roff, rsize, chars;
    };
    std::vector<SecRec> secs;
    for (uint16_t i = 0; i < num_sec; ++i) {
        const size_t sh = sec_tbl + i * 40;
        char nm[9]{};
        std::memcpy(nm, raw.data() + sh, 8);
        SecRec s{};
        s.name = nm;
        s.vsize = ReadLE<uint32_t>(raw, sh + 8);
        s.vaddr = ReadLE<uint32_t>(raw, sh + 12);
        s.rsize = ReadLE<uint32_t>(raw, sh + 16);
        s.roff  = ReadLE<uint32_t>(raw, sh + 20);
        s.chars = ReadLE<uint32_t>(raw, sh + 36);
        secs.push_back(s);

        const uint64_t map_va = img_base + s.vaddr;
        const uint64_t map_sz = kAlignUp(std::max(s.vsize, s.rsize));
        if (map_sz == 0) continue;
        void* p = MapFixed(map_va, map_sz, PROT_READ | PROT_WRITE);
        const size_t copy_len = std::min<size_t>({static_cast<size_t>(s.rsize), static_cast<size_t>(map_sz),
                                                  (s.roff < raw.size()) ? (raw.size() - s.roff) : 0});
        if (copy_len > 0) {
            std::memcpy(p, raw.data() + s.roff, copy_len);
        }
        const bool is_exec = (s.chars & 0x20000000u) != 0;
        const bool is_write = (s.chars & 0x80000000u) != 0;
        g_readable_regions.push_back(WritableRegion{map_va, map_sz});
        if (is_exec) {
            mprotect(p, map_sz, PROT_READ | PROT_EXEC);
            sys_icache_invalidate(p, map_sz);
            g_orig_exec_regions.push_back(WritableRegion{map_va, map_sz});
        } else {
            // Protect BOTH read-only and writable PE data as PROT_READ; writable sections track dirty pages!
            mprotect(p, map_sz, PROT_READ);
            if (is_write) {
                g_writable_regions.push_back(WritableRegion{map_va, map_sz});
            }
        }
    }

    // Parse real PE TLS directory template (DataDirectory[9] at opt+112+9*8)
    const uint32_t tls_dir_rva = ReadLE<uint32_t>(raw, pe_off + 24 + 112 + 9 * 8);
    if (tls_dir_rva != 0) {
        auto rva_to_off = [&](uint32_t rva) -> size_t {
            for (const auto& s : secs) {
                if (rva >= s.vaddr && rva < s.vaddr + s.vsize) {
                    return s.roff + (rva - s.vaddr);
                }
            }
            return SIZE_MAX;
        };
        const size_t toff = rva_to_off(tls_dir_rva);
        if (toff != SIZE_MAX) {
            const uint64_t s_va = ReadLE<uint64_t>(raw, toff);
            const uint64_t e_va = ReadLE<uint64_t>(raw, toff + 8);
            if (e_va > s_va && s_va >= img_base) {
                const size_t raw_off = rva_to_off(static_cast<uint32_t>(s_va - img_base));
                const size_t raw_len = static_cast<size_t>(e_va - s_va);
                if (raw_off != SIZE_MAX && raw_off + raw_len <= raw.size()) {
                    g_tls_template_bytes.assign(raw.begin() + raw_off, raw.begin() + raw_off + raw_len);
                }
            }
        }
    }

    // Map HEAP, TLS_PTRS, TLS_BLOCK0, MOCK_STUB, COFF, and GUEST_STACK
    MapFixed(g_heap_base, kHeapSize, PROT_READ);
    g_writable_regions.push_back(WritableRegion{g_heap_base, kHeapSize});
    g_readable_regions.push_back(WritableRegion{g_heap_base, kHeapSize});

    void* tp = MapFixed(g_tls_ptrs_base, kTlsPtrsSize, PROT_READ | PROT_WRITE);
    uint64_t blk0 = g_tls_block0_base;
    std::memcpy(tp, &blk0, 8);
    mprotect(tp, kTlsPtrsSize, PROT_READ);
    g_readable_regions.push_back(WritableRegion{g_tls_ptrs_base, kTlsPtrsSize});

    void* tb = MapFixed(g_tls_block0_base, kTlsBlock0Size, PROT_READ | PROT_WRITE);
    if (!g_tls_template_bytes.empty()) {
        std::memcpy(tb, g_tls_template_bytes.data(),
                    std::min<size_t>(g_tls_template_bytes.size(), kTlsBlock0Size));
    }
    mprotect(tb, kTlsBlock0Size, PROT_READ);
    g_writable_regions.push_back(WritableRegion{g_tls_block0_base, kTlsBlock0Size});
    g_readable_regions.push_back(WritableRegion{g_tls_block0_base, kTlsBlock0Size});

    // Build 256 mock dispatch stubs at g_mock_stub_base (each: `mov r10d, idx; jmp qword ptr [rip + common_ptr]`)
    void* ms = MapFixed(g_mock_stub_base, kMockStubSize, PROT_READ | PROT_WRITE);
    const uint64_t common_va = reinterpret_cast<uint64_t>(&mock_common_entry);
    const uint64_t ptr_va = g_mock_stub_base + 0xF000ULL;
    std::memcpy(reinterpret_cast<uint8_t*>(ms) + 0xF000ULL, &common_va, 8);
    for (uint32_t i = 0; i < kMaxMockSlots; ++i) {
        uint8_t* p = reinterpret_cast<uint8_t*>(ms) + i * kMockSlotStride;
        const uint64_t stub_va = g_mock_stub_base + i * kMockSlotStride;
        // 41 BA <imm32> = mov r10d, i
        p[0] = 0x41;
        p[1] = 0xBA;
        std::memcpy(p + 2, &i, 4);
        // FF 25 <rel32> = jmp qword ptr [rip + rel32] -> loads common_va from ptr_va (ASLR-independent)
        p[6] = 0xFF;
        p[7] = 0x25;
        const int32_t rel32 = static_cast<int32_t>(static_cast<int64_t>(ptr_va) - static_cast<int64_t>(stub_va + 12));
        std::memcpy(p + 8, &rel32, 4);
        std::memset(p + 12, 0xCC, 4);
    }
    // Build zero-footprint __chkstk stub at g_chkstk_stub_va (uses RW page at g_chkstk_data_va):
    //   mov [rip + saved_r10], r10        ; 4C 89 15 rel32
    //   pop r10                           ; 41 5A
    //   mov [rip + ret_va], r10           ; 4C 89 15 rel32
    //   mov qword ptr [rsp - 8], 0        ; 48 C7 44 24 F8 00 00 00 00
    //   mov r10, [rip + saved_r10]        ; 4C 8B 15 rel32
    //   jmp qword ptr [rip + ret_va]      ; FF 25 rel32
    {
        uint8_t* cs = reinterpret_cast<uint8_t*>(ms) + (g_chkstk_stub_va - g_mock_stub_base);
        const uint64_t saved_va = g_chkstk_data_va;
        const uint64_t ret_va   = g_chkstk_data_va + 8ULL;
        const auto put_rel32 = [&](size_t patch_off, size_t next_off, uint64_t target_va) {
            const int32_t r = static_cast<int32_t>(
                static_cast<int64_t>(target_va) - static_cast<int64_t>(g_chkstk_stub_va + next_off)
            );
            std::memcpy(cs + patch_off, &r, 4);
        };
        cs[0] = 0x4Cu; cs[1] = 0x89u; cs[2] = 0x15u; put_rel32(3, 7, saved_va);
        cs[7] = 0x41u; cs[8] = 0x5Au;
        cs[9] = 0x4Cu; cs[10] = 0x89u; cs[11] = 0x15u; put_rel32(12, 16, ret_va);
        cs[16] = 0x48u; cs[17] = 0xC7u; cs[18] = 0x44u; cs[19] = 0x24u; cs[20] = 0xF8u;
        std::memset(cs + 21, 0, 4);
        cs[25] = 0x4Cu; cs[26] = 0x8Bu; cs[27] = 0x15u; put_rel32(28, 32, saved_va);
        cs[32] = 0xFFu; cs[33] = 0x25u; put_rel32(34, 38, ret_va);
        std::memset(cs + 38, 0xCC, 26);
    }
    mprotect(ms, 0xD000ULL, PROT_READ | PROT_EXEC);
    mprotect(reinterpret_cast<uint8_t*>(ms) + 0xD000ULL, kPageSize, PROT_READ | PROT_WRITE);
    mprotect(reinterpret_cast<uint8_t*>(ms) + 0xE000ULL, kMockStubSize - 0xE000ULL, PROT_READ | PROT_EXEC);
    sys_icache_invalidate(ms, kMockStubSize);

    // Reserve COFF space as PROT_NONE initially
    MapFixed(g_coff_base, kCoffMaxSize, PROT_NONE);

    // Map guest stack with top/bottom 4KiB PROT_NONE guard pages
    MapFixed(g_guest_stack_base, kGuestStackSize, PROT_READ | PROT_WRITE);
    mprotect(reinterpret_cast<void*>(g_guest_stack_base), kPageSize, PROT_NONE);
    mprotect(reinterpret_cast<void*>(g_guest_stack_base + kGuestStackSize - kPageSize), kPageSize, PROT_NONE);
    g_readable_regions.push_back(WritableRegion{g_guest_stack_base + kPageSize, kGuestStackSize - 2ULL * kPageSize});
}

void RestoreDirtyPages() {
    const size_t n = g_dirty_count;
    for (size_t i = 0; i < n; ++i) {
        const uint64_t pg = g_dirty_pages[i].page_addr;
        if (std::memcmp(reinterpret_cast<const void*>(pg), g_dirty_pages[i].saved, kPageSize) != 0) {
            std::memcpy(reinterpret_cast<void*>(pg), g_dirty_pages[i].saved, kPageSize);
        }
        mprotect(reinterpret_cast<void*>(pg), kPageSize, PROT_READ);
    }
    g_dirty_count = 0;
}

std::vector<uint8_t> HexDecode(const std::string& hex) {
    std::vector<uint8_t> out;
    out.reserve(hex.size() / 2);
    auto nib = [](char c) -> uint8_t {
        if (c >= '0' && c <= '9') return static_cast<uint8_t>(c - '0');
        if (c >= 'a' && c <= 'f') return static_cast<uint8_t>(c - 'a' + 10);
        if (c >= 'A' && c <= 'F') return static_cast<uint8_t>(c - 'A' + 10);
        return 0;
    };
    for (size_t i = 0; i + 1 < hex.size(); i += 2) {
        out.push_back(static_cast<uint8_t>((nib(hex[i]) << 4) | nib(hex[i + 1])));
    }
    return out;
}

std::string HexEncode(const uint8_t* data, size_t len) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(len * 2);
    for (size_t i = 0; i < len; ++i) {
        out[i * 2]     = kHex[data[i] >> 4];
        out[i * 2 + 1] = kHex[data[i] & 0xF];
    }
    return out;
}

uint64_t ParseHexU64(const std::string& s) {
    return std::stoull(s, nullptr, 16);
}

struct SavedWriteBatch {
    std::vector<std::pair<uint64_t, uint64_t>> page_spans;
    std::vector<SavedPatch> patches;
};

void ProtectPageSpans(const std::vector<std::pair<uint64_t, uint64_t>>& spans, int prot) {
    for (const auto& [beg, end] : spans) {
        if (end > beg) {
            mprotect(reinterpret_cast<void*>(beg), end - beg, prot);
        }
    }
}

SavedWriteBatch ApplyTempWritesBatch(const std::vector<std::pair<uint64_t, std::vector<uint8_t>>>& write_specs) {
    SavedWriteBatch batch{};
    std::vector<std::pair<uint64_t, uint64_t>> raw_spans;
    raw_spans.reserve(write_specs.size());
    for (const auto& ws : write_specs) {
        if (!ws.second.empty()) {
            raw_spans.emplace_back(kAlignDown(ws.first), kAlignUp(ws.first + ws.second.size()));
        }
    }
    if (raw_spans.empty()) return batch;

    std::sort(raw_spans.begin(), raw_spans.end());
    batch.page_spans.reserve(raw_spans.size());
    for (const auto& sp : raw_spans) {
        if (batch.page_spans.empty() || sp.first > batch.page_spans.back().second) {
            batch.page_spans.push_back(sp);
        } else if (sp.second > batch.page_spans.back().second) {
            batch.page_spans.back().second = sp.second;
        }
    }

    batch.patches.reserve(write_specs.size());
    ProtectPageSpans(batch.page_spans, PROT_READ | PROT_WRITE);
    for (const auto& ws : write_specs) {
        SavedPatch sp{};
        sp.va = ws.first;
        if (!ws.second.empty()) {
            sp.orig.resize(ws.second.size());
            std::memcpy(sp.orig.data(), reinterpret_cast<const void*>(ws.first), ws.second.size());
            std::memcpy(reinterpret_cast<void*>(ws.first), ws.second.data(), ws.second.size());
        }
        batch.patches.push_back(std::move(sp));
    }
    ProtectPageSpans(batch.page_spans, PROT_READ);
    return batch;
}

void RevertTempWritesBatch(const SavedWriteBatch& batch) {
    if (batch.page_spans.empty()) return;
    ProtectPageSpans(batch.page_spans, PROT_READ | PROT_WRITE);
    for (auto it = batch.patches.rbegin(); it != batch.patches.rend(); ++it) {
        if (!it->orig.empty()) {
            std::memcpy(reinterpret_cast<void*>(it->va), it->orig.data(), it->orig.size());
        }
    }
    ProtectPageSpans(batch.page_spans, PROT_READ);
}

void PatchTextJump(uint64_t target_va, uint64_t stub_va, uint8_t saved_out[5]) {
    const uint64_t pg_beg = kAlignDown(target_va);
    const uint64_t pg_end = kAlignUp(target_va + 5);
    mprotect(reinterpret_cast<void*>(pg_beg), pg_end - pg_beg, PROT_READ | PROT_WRITE);
    std::memcpy(saved_out, reinterpret_cast<const void*>(target_va), 5);
    uint8_t jmp[5];
    jmp[0] = 0xE9;
    const int64_t rel = static_cast<int64_t>(stub_va) - static_cast<int64_t>(target_va + 5);
    const int32_t rel32 = static_cast<int32_t>(rel);
    std::memcpy(jmp + 1, &rel32, 4);
    std::memcpy(reinterpret_cast<void*>(target_va), jmp, 5);
    mprotect(reinterpret_cast<void*>(pg_beg), pg_end - pg_beg, PROT_READ | PROT_EXEC);
    sys_icache_invalidate(reinterpret_cast<void*>(pg_beg), pg_end - pg_beg);
}

void UnpatchTextJump(uint64_t target_va, const uint8_t saved[5]) {
    const uint64_t pg_beg = kAlignDown(target_va);
    const uint64_t pg_end = kAlignUp(target_va + 5);
    mprotect(reinterpret_cast<void*>(pg_beg), pg_end - pg_beg, PROT_READ | PROT_WRITE);
    std::memcpy(reinterpret_cast<void*>(target_va), saved, 5);
    mprotect(reinterpret_cast<void*>(pg_beg), pg_end - pg_beg, PROT_READ | PROT_EXEC);
    sys_icache_invalidate(reinterpret_cast<void*>(pg_beg), pg_end - pg_beg);
}

struct WriteDiffRun {
    uint64_t va;
    std::vector<uint8_t> bytes;
};

std::vector<WriteDiffRun> CollectDirtyWriteRuns() {
    std::vector<size_t> order(g_dirty_count);
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [](size_t a, size_t b) {
        return g_dirty_pages[a].page_addr < g_dirty_pages[b].page_addr;
    });
    std::vector<WriteDiffRun> runs;
    for (size_t idx : order) {
        const uint64_t pg = g_dirty_pages[idx].page_addr;
        const uint8_t* cur = reinterpret_cast<const uint8_t*>(pg);
        const uint8_t* old = g_dirty_pages[idx].saved;
        if (std::memcmp(cur, old, kPageSize) == 0) continue;
        size_t i = 0;
        while (i < kPageSize) {
            if (cur[i] == old[i]) { ++i; continue; }
            size_t j = i + 1;
            while (j < kPageSize && cur[j] != old[j]) ++j;
            const uint64_t run_va = pg + i;
            if (!runs.empty() && runs.back().va + runs.back().bytes.size() == run_va) {
                runs.back().bytes.insert(runs.back().bytes.end(), cur + i, cur + j);
            } else {
                runs.push_back(WriteDiffRun{run_va, std::vector<uint8_t>(cur + i, cur + j)});
            }
            i = j;
        }
    }
    return runs;
}

struct MockSpecInput {
    uint32_t slot = 0;
    uint64_t target_va = 0;
    bool     patched_text = false;
    std::vector<uint64_t> ret_rax_seq;
    std::vector<std::array<uint8_t, 16>> ret_xmm0_seq;
    uint32_t n_int_args = 4;
    uint32_t n_xmm_args = 0;
    uint32_t out_write_mask = 0;
    uint32_t out_write_len = 0;
    std::vector<std::vector<uint8_t>> out_write_seq;
};

struct GuestRunCapture {
    std::string status;
    uint64_t out_rax = 0;
    std::array<uint8_t, 16> out_xmm0{};
    std::array<uint8_t, 16> out_xmm1{};
    uint32_t out_mxcsr = 0;
    bool rsp_ok = false;
    uint32_t gpr_clobber = 0;
    uint32_t xmm_clobber = 0;
    int fault_sig = 0;
    uint64_t fault_addr = 0;
    uint64_t fault_rip = 0;
    std::vector<std::string> read_hexes;
    std::vector<WriteDiffRun> dirty_runs;
    std::map<uint64_t, std::vector<uint8_t>> dirty_page_final;
    std::map<uint64_t, std::vector<uint8_t>> dirty_page_init;
    std::vector<MockTraceEntry> calls;
};

std::vector<uint32_t> ApplyMockPatches(const std::vector<MockSpecInput>& mock_specs) {
    std::vector<uint32_t> active_mocks;
    active_mocks.reserve(mock_specs.size());
    for (const auto& ms : mock_specs) {
        if (ms.slot < kMaxMockSlots) {
            MockAction act{};
            act.slot_idx = ms.slot;
            act.target_va = ms.target_va;
            act.patched_text = ms.patched_text;
            act.ret_rax_seq = ms.ret_rax_seq;
            act.ret_xmm0_seq = ms.ret_xmm0_seq;
            act.call_count = 0;
            act.out_write_mask = ms.out_write_mask;
            act.out_write_len = ms.out_write_len;
            act.out_write_seq = ms.out_write_seq;
            if (act.patched_text) {
                PatchTextJump(act.target_va, g_mock_stub_base + ms.slot * kMockSlotStride, act.saved_bytes);
            }
            g_mocks[ms.slot] = std::move(act);
            active_mocks.push_back(ms.slot);
        }
    }
    return active_mocks;
}

void ResetMockCounters(const std::vector<uint32_t>& active_mocks) {
    g_call_trace.clear();
    for (uint32_t slot : active_mocks) {
        g_mocks[slot].call_count = 0;
    }
}

void RevertMockPatches(const std::vector<uint32_t>& active_mocks) {
    for (auto it = active_mocks.rbegin(); it != active_mocks.rend(); ++it) {
        const auto& act = g_mocks[*it];
        if (act.patched_text) {
            UnpatchTextJump(act.target_va, act.saved_bytes);
        }
        g_mocks[*it] = MockAction{};
    }
}

GuestRunCapture RunSingleGuestCall(
    GuestCallState st,
    const std::vector<uint64_t>& stack_args,
    const std::vector<std::pair<uint64_t, std::vector<uint8_t>>>& write_specs,
    const std::vector<MockSpecInput>& mock_specs,
    const std::vector<std::pair<uint64_t, size_t>>& reads,
    uint32_t timeout_ms,
    const std::vector<uint32_t>* prepatched_mocks = nullptr,
    bool preapplied_writes = false,
    bool capture_dirty_pages = false
) {
    // Prepare guest stack shadow space (zero 64 KiB below RSP + 2 KiB above) + stack args
    std::memset(reinterpret_cast<void*>(st.guest_rsp_init - 0x40000ULL), 0, 0x40800ULL);
    for (size_t i = 0; i < stack_args.size(); ++i) {
        const uint64_t sval = stack_args[i];
        std::memcpy(reinterpret_cast<void*>(st.guest_rsp_init + 0x20 + i * 8), &sval, 8);
    }

    SavedWriteBatch owned_writes{};
    if (!preapplied_writes && !write_specs.empty()) {
        owned_writes = ApplyTempWritesBatch(write_specs);
    }

    std::vector<uint32_t> owned_mocks;
    if (prepatched_mocks == nullptr) {
        owned_mocks = ApplyMockPatches(mock_specs);
        ResetMockCounters(owned_mocks);
    } else {
        ResetMockCounters(*prepatched_mocks);
    }

    g_dirty_count = 0;
#ifdef __APPLE__
    for (uint64_t pg : g_extra_predirty_pages) {
        PreDirtyNeighborhood(pg, -1, 1);
    }
    for (const auto& ws : write_specs) {
        if (!ws.second.empty()) {
            PreDirtyNeighborhood(ws.first, -1, 1);
            const uint64_t pg_end = kAlignDown(ws.first + ws.second.size()) + kPageSize;
            for (uint64_t pg = kAlignDown(ws.first); pg <= pg_end; pg += kPageSize) {
                PreDirtyPage(pg);
            }
        }
    }
    for (int i = 0; i < 4; ++i) {
        if (IsInWritableRegion(kAlignDown(st.int_args[i]))) {
            PreDirtyNeighborhood(st.int_args[i], -1, 2);
        }
    }
    for (uint64_t a : stack_args) {
        if (IsInWritableRegion(kAlignDown(a))) {
            PreDirtyNeighborhood(a, -1, 2);
        }
    }
    for (uint64_t pg = g_heap_base; pg < g_heap_base + 0x24000ULL; pg += kPageSize) {
        PreDirtyPage(pg);
    }
    for (const auto& ms : mock_specs) {
        for (uint64_t r : ms.ret_rax_seq) {
            if (IsInWritableRegion(kAlignDown(r))) {
                PreDirtyNeighborhood(r, -1, 1);
            }
        }
    }
    PreDirtyPage(g_tls_block0_base);
    PreDirtyPage(g_tls_block0_base + kPageSize);
#endif
    g_fault_sig = 0;
    g_fault_addr = 0;
    g_fault_rip = 0;

    if (sigsetjmp(g_jmp_buf, 1) == 0) {
        g_in_guest = 1;
        ArmTimeoutMs(timeout_ms);
        invoke_win64_trampoline(&st);
        ArmTimeoutMs(0);
        g_in_guest = 0;
    } else {
        ArmTimeoutMs(0);
        g_in_guest = 0;
    }

    GuestRunCapture cap{};
    cap.dirty_runs = CollectDirtyWriteRuns();
    if (capture_dirty_pages) {
        for (size_t i = 0; i < g_dirty_count; ++i) {
            const uint64_t pg = g_dirty_pages[i].page_addr;
            if (pg >= g_guest_stack_base && pg < g_guest_stack_base + kGuestStackSize) continue;
            const uint8_t* cur = reinterpret_cast<const uint8_t*>(pg);
            const uint8_t* old = g_dirty_pages[i].saved;
            if (std::memcmp(cur, old, kPageSize) == 0) continue;
            cap.dirty_page_final[pg].assign(cur, cur + kPageSize);
            cap.dirty_page_init[pg].assign(old, old + kPageSize);
        }
    }
    cap.read_hexes.reserve(reads.size());
    for (const auto& [rva, rlen] : reads) {
        cap.read_hexes.push_back(HexEncode(reinterpret_cast<const uint8_t*>(rva), rlen));
    }
    cap.calls = g_call_trace;

    if (prepatched_mocks == nullptr) {
        RevertMockPatches(owned_mocks);
    }
    RestoreDirtyPages();
    if (!preapplied_writes && !owned_writes.page_spans.empty()) {
        RevertTempWritesBatch(owned_writes);
    }

    cap.status = "ok";
    if (g_fault_sig == SIGALRM) {
        cap.status = "timeout";
    } else if (g_fault_sig != 0 || st.completed_ok == 0) {
        cap.status = "fault";
    } else if (st.out_rsp_after != st.guest_rsp_init) {
        cap.status = "rsp_mismatch";
    } else if (st.callee_gpr_clobber_mask != 0 || st.callee_xmm_clobber_mask != 0) {
        cap.status = "callee_clobber";
    }
    cap.out_rax = st.out_rax;
    std::memcpy(cap.out_xmm0.data(), st.out_xmm0, 16);
    std::memcpy(cap.out_xmm1.data(), st.out_xmm1, 16);
    cap.out_mxcsr = st.out_mxcsr;
    cap.rsp_ok = (st.out_rsp_after == st.guest_rsp_init);
    cap.gpr_clobber = st.callee_gpr_clobber_mask;
    cap.xmm_clobber = st.callee_xmm_clobber_mask;
    cap.fault_sig = static_cast<int>(g_fault_sig);
    cap.fault_addr = g_fault_addr;
    cap.fault_rip = g_fault_rip;
    return cap;
}

bool StrictF32Equal(uint32_t a_bits, uint32_t b_bits) noexcept {
    if (a_bits == b_bits) return true;
    const uint32_t a_exp = (a_bits >> 23) & 0xFFu;
    const uint32_t b_exp = (b_bits >> 23) & 0xFFu;
    const bool a_nan = (a_exp == 0xFFu) && ((a_bits & 0x7FFFFFu) != 0);
    const bool b_nan = (b_exp == 0xFFu) && ((b_bits & 0x7FFFFFu) != 0);
    if (a_nan || b_nan) {
        return a_nan && b_nan && ((a_bits >> 31) == (b_bits >> 31));
    }
    return false;
}

bool StrictF64Equal(uint64_t a_bits, uint64_t b_bits) noexcept {
    if (a_bits == b_bits) return true;
    const uint64_t a_exp = (a_bits >> 52) & 0x7FFULL;
    const uint64_t b_exp = (b_bits >> 52) & 0x7FFULL;
    const bool a_nan = (a_exp == 0x7FFULL) && ((a_bits & 0x000FFFFFFFFFFFFFULL) != 0ULL);
    const bool b_nan = (b_exp == 0x7FFULL) && ((b_bits & 0x000FFFFFFFFFFFFFULL) != 0ULL);
    if (a_nan || b_nan) {
        return a_nan && b_nan && ((a_bits >> 63) == (b_bits >> 63));
    }
    return false;
}

void ParseCallInputs(
    size_t n_stack,
    size_t n_writes,
    size_t n_mocks,
    size_t n_reads,
    GuestCallState& st,
    std::vector<uint64_t>& stack_args,
    std::vector<std::pair<uint64_t, std::vector<uint8_t>>>& write_specs,
    std::vector<MockSpecInput>& mock_specs,
    std::vector<std::pair<uint64_t, size_t>>& reads,
    bool parse_stk_mock_fields = false
) {
    {
        std::string aline;
        std::getline(std::cin, aline);
        std::istringstream ass(aline);
        for (int i = 0; i < 4; ++i) {
            std::string h;
            ass >> h;
            st.int_args[i] = ParseHexU64(h);
        }
        for (int i = 0; i < 4; ++i) {
            std::string h;
            ass >> h;
            auto b = HexDecode(h);
            if (b.size() >= 16) std::memcpy(st.xmm_args[i], b.data(), 16);
        }
    }
    stack_args.reserve(n_stack);
    for (size_t i = 0; i < n_stack; ++i) {
        std::string sline;
        std::getline(std::cin, sline);
        stack_args.push_back(ParseHexU64(sline));
    }
    write_specs.reserve(n_writes);
    for (size_t i = 0; i < n_writes; ++i) {
        std::string wline;
        std::getline(std::cin, wline);
        std::istringstream wss(wline);
        std::string va_hex, data_hex;
        wss >> va_hex >> data_hex;
        write_specs.emplace_back(ParseHexU64(va_hex), HexDecode(data_hex));
    }
    mock_specs.reserve(n_mocks);
    for (size_t i = 0; i < n_mocks; ++i) {
        std::string mline;
        std::getline(std::cin, mline);
        std::istringstream mss(mline);
        MockSpecInput ms{};
        std::string mva_hex;
        int patch_txt = 0;
        size_t nr = 0, nx = 0;
        mss >> ms.slot >> mva_hex >> patch_txt >> nr;
        ms.target_va = ParseHexU64(mva_hex);
        ms.patched_text = (patch_txt != 0);
        for (size_t j = 0; j < nr; ++j) {
            std::string rh;
            mss >> rh;
            ms.ret_rax_seq.push_back(ParseHexU64(rh));
        }
        mss >> nx;
        for (size_t j = 0; j < nx; ++j) {
            std::string xh;
            mss >> xh;
            auto xb = HexDecode(xh);
            std::array<uint8_t, 16> xa{};
            if (xb.size() >= 16) std::memcpy(xa.data(), xb.data(), 16);
            ms.ret_xmm0_seq.push_back(xa);
        }
        if (mss >> ms.n_int_args) {
            uint32_t nxm = 0;
            if (mss >> nxm) ms.n_xmm_args = nxm;
            if (parse_stk_mock_fields) {
                std::string owm_hex;
                if (mss >> owm_hex) {
                    ms.out_write_mask = static_cast<uint32_t>(ParseHexU64(owm_hex));
                    uint32_t owl = 0;
                    if (mss >> owl) ms.out_write_len = owl;
                    size_t n_ow = 0;
                    if (mss >> n_ow) {
                        ms.out_write_seq.reserve(n_ow);
                        for (size_t j = 0; j < n_ow; ++j) {
                            std::string owh;
                            mss >> owh;
                            ms.out_write_seq.push_back(owh == "-" ? std::vector<uint8_t>{} : HexDecode(owh));
                        }
                    }
                }
            }
        }
        mock_specs.push_back(std::move(ms));
    }
    reads.reserve(n_reads);
    for (size_t i = 0; i < n_reads; ++i) {
        std::string rline;
        std::getline(std::cin, rline);
        std::istringstream rss(rline);
        std::string va_hex;
        size_t len = 0;
        rss >> va_hex >> len;
        reads.emplace_back(ParseHexU64(va_hex), len);
    }
}

bool StackSnapsRelocEqual(
    const std::vector<uint8_t>& osnap,
    const std::vector<uint8_t>& csnap,
    uint64_t o_rsp_init,
    uint64_t c_rsp_init,
    int64_t stk_delta,
    uint64_t o_ptr,
    size_t max_cmp_bytes = SIZE_MAX,
    int64_t alt_stk_delta = 0,
    bool has_alt_delta = false
) noexcept {
    const size_t cmp_len = std::min(osnap.size(), max_cmp_bytes);
    if (cmp_len > csnap.size()) return false;
    if (cmp_len == 0) return true;
    if (std::memcmp(osnap.data(), csnap.data(), cmp_len) == 0) return true;
    size_t i = 0;
    while (i < cmp_len) {
        if (osnap[i] == csnap[i]) {
            ++i;
            continue;
        }
        const size_t rem = static_cast<size_t>((o_ptr + i) & 7ULL);
        if (i < rem) return false;
        const size_t p = i - rem;
        if (p + 8 > cmp_len) return false;
        uint64_t ow = 0, cw = 0;
        std::memcpy(&ow, osnap.data() + p, 8);
        std::memcpy(&cw, csnap.data() + p, 8);
        const bool o_stk = (g_guest_stack_base + kPageSize <= ow && ow < o_rsp_init);
        const bool c_stk = (g_guest_stack_base + kPageSize <= cw && cw < c_rsp_init);
        const int64_t wd = static_cast<int64_t>(cw) - static_cast<int64_t>(ow);
        const bool delta_ok = (wd == stk_delta) || (has_alt_delta && wd == alt_stk_delta);
        if (!o_stk || !c_stk || !delta_ok) {
            return false;
        }
        i = p + 8;
    }
    return true;
}

void ExecuteAndCompareDiffPair(
    const GuestCallState& st_orig,
    const GuestCallState& st_cand,
    const std::string& ret_kind,
    const std::vector<uint64_t>& stack_args,
    const std::vector<std::pair<uint64_t, std::vector<uint8_t>>>& write_specs,
    const std::vector<MockSpecInput>& mock_specs,
    const std::vector<std::pair<uint64_t, size_t>>& reads,
    uint32_t timeout_ms,
    bool stack_reloc,
    uint64_t orig_local_hi_delta,
    size_t max_snap_bytes,
    bool reloc_dirty_mem = false
) {
    const auto active_mocks = ApplyMockPatches(mock_specs);
    const SavedWriteBatch write_batch = ApplyTempWritesBatch(write_specs);
    if (stack_reloc) {
        g_snap_local_hi = st_orig.guest_rsp_init - orig_local_hi_delta;
        g_snap_max_bytes = max_snap_bytes;
    } else {
        g_snap_local_hi = st_orig.guest_rsp_init - 8ULL;
        g_snap_max_bytes = 0;
    }
    struct ChkstkPatch {
        uint64_t va;
        uint8_t saved[5];
    };
    std::vector<ChkstkPatch> chkstk_patches;
    if (stack_reloc) {
        for (uint64_t crva : g_chkstk_rvas) {
            const uint64_t chkstk_va = g_image_base + crva;
            bool chkstk_mocked = false;
            for (const auto& ms : mock_specs) {
                if (ms.patched_text && ms.target_va == chkstk_va) {
                    chkstk_mocked = true;
                    break;
                }
            }
            if (!chkstk_mocked && IsInOrigExecRange(chkstk_va, 5)) {
                ChkstkPatch cp{};
                cp.va = chkstk_va;
                PatchTextJump(chkstk_va, g_chkstk_stub_va, cp.saved);
                chkstk_patches.push_back(cp);
            }
        }
    }
    const GuestRunCapture ores = RunSingleGuestCall(
        st_orig, stack_args, write_specs, mock_specs, reads, timeout_ms, &active_mocks, true, reloc_dirty_mem
    );
    for (auto it = chkstk_patches.rbegin(); it != chkstk_patches.rend(); ++it) {
        UnpatchTextJump(it->va, it->saved);
    }

    if (stack_reloc) {
        g_snap_local_hi = st_cand.guest_rsp_init - 8ULL;
        g_snap_max_bytes = max_snap_bytes;
    } else {
        g_snap_local_hi = st_cand.guest_rsp_init - 8ULL;
        g_snap_max_bytes = 0;
    }
    const GuestRunCapture cres = RunSingleGuestCall(
        st_cand, stack_args, write_specs, mock_specs, reads, timeout_ms, &active_mocks, true, reloc_dirty_mem
    );

    g_snap_local_hi = 0;
    g_snap_max_bytes = 0;
    RevertTempWritesBatch(write_batch);
    RevertMockPatches(active_mocks);

    bool ok = true;
    std::string reason;
    std::ostringstream detail;

    if (ores.status != "ok" || cres.status != "ok") {
        ok = false;
        reason = "exec_error";
        detail << "orig=" << ores.status << "(sig=" << ores.fault_sig << ",rip=0x" << std::hex << ores.fault_rip
               << ") cand=" << cres.status << "(sig=" << std::dec << cres.fault_sig << ",rip=0x" << std::hex << cres.fault_rip << ")";
    }

    if (ok && ret_kind != "void") {
        if (ret_kind == "u8") {
            if ((ores.out_rax & 0xFFu) != (cres.out_rax & 0xFFu)) {
                ok = false; reason = "ret_u8";
                detail << "orig=0x" << std::hex << (ores.out_rax & 0xFFu) << " cand=0x" << (cres.out_rax & 0xFFu);
            }
        } else if (ret_kind == "u16") {
            if ((ores.out_rax & 0xFFFFu) != (cres.out_rax & 0xFFFFu)) {
                ok = false; reason = "ret_u16";
                detail << "orig=0x" << std::hex << (ores.out_rax & 0xFFFFu) << " cand=0x" << (cres.out_rax & 0xFFFFu);
            }
        } else if (ret_kind == "u32") {
            if (static_cast<uint32_t>(ores.out_rax) != static_cast<uint32_t>(cres.out_rax)) {
                ok = false; reason = "ret_u32";
                detail << "orig=0x" << std::hex << static_cast<uint32_t>(ores.out_rax)
                       << " cand=0x" << static_cast<uint32_t>(cres.out_rax);
            }
        } else if (ret_kind == "u64") {
            if (ores.out_rax != cres.out_rax) {
                ok = false; reason = "ret_u64";
                detail << "orig=0x" << std::hex << ores.out_rax << " cand=0x" << cres.out_rax;
            }
        } else if (ret_kind == "f32" || ret_kind == "f32_exact") {
            uint32_t ob = 0, cb = 0;
            std::memcpy(&ob, ores.out_xmm0.data(), 4);
            std::memcpy(&cb, cres.out_xmm0.data(), 4);
            if (!StrictF32Equal(ob, cb)) {
                ok = false; reason = "ret_f32";
                detail << "orig=0x" << std::hex << ob << " cand=0x" << cb;
            }
        } else if (ret_kind == "f64" || ret_kind == "f64_exact") {
            if (std::memcmp(ores.out_xmm0.data(), cres.out_xmm0.data(), 8) != 0) {
                ok = false; reason = "ret_f64";
                detail << "orig=" << HexEncode(ores.out_xmm0.data(), 8)
                       << " cand=" << HexEncode(cres.out_xmm0.data(), 8);
            }
        } else if (ret_kind == "vec4f") {
            for (int lane = 0; lane < 4; ++lane) {
                uint32_t ob = 0, cb = 0;
                std::memcpy(&ob, ores.out_xmm0.data() + lane * 4, 4);
                std::memcpy(&cb, cres.out_xmm0.data() + lane * 4, 4);
                if (!StrictF32Equal(ob, cb)) {
                    ok = false; reason = "ret_vec4f";
                    detail << "lane=" << lane << " orig=0x" << std::hex << ob << " cand=0x" << cb;
                    break;
                }
            }
        } else if (ret_kind == "xmm0_bits") {
            if (ores.out_xmm0 != cres.out_xmm0) {
                ok = false; reason = "ret_xmm0_bits";
                detail << "orig=" << HexEncode(ores.out_xmm0.data(), 16)
                       << " cand=" << HexEncode(cres.out_xmm0.data(), 16);
            }
        } else {
            ok = false; reason = "bad_ret_kind";
            detail << ret_kind;
        }
    }

    bool has_stk_delta = false;
    int64_t stk_delta = 0;
    std::set<int64_t> extra_stk_deltas;

    if (!reloc_dirty_mem && ok) {
        if (ores.dirty_runs.size() != cres.dirty_runs.size()) {
            ok = false; reason = "write_set_count";
            detail << "orig_runs=" << ores.dirty_runs.size() << " cand_runs=" << cres.dirty_runs.size();
        } else {
            for (size_t i = 0; i < ores.dirty_runs.size(); ++i) {
                if (ores.dirty_runs[i].va != cres.dirty_runs[i].va ||
                    ores.dirty_runs[i].bytes != cres.dirty_runs[i].bytes) {
                    ok = false; reason = "write_set_diff";
                    detail << "run=" << i << " orig=0x" << std::hex << ores.dirty_runs[i].va
                           << "(" << std::dec << ores.dirty_runs[i].bytes.size() << "B)"
                           << " cand=0x" << std::hex << cres.dirty_runs[i].va
                           << "(" << std::dec << cres.dirty_runs[i].bytes.size() << "B)";
                    break;
                }
            }
        }
    }

    if (ok) {
        if (ores.calls.size() != cres.calls.size()) {
            ok = false; reason = "call_count";
            detail << "orig_calls=" << ores.calls.size() << " cand_calls=" << cres.calls.size();
        } else {
            std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> arity;
            for (const auto& ms : mock_specs) {
                arity[ms.target_va] = {ms.n_int_args, ms.n_xmm_args};
            }
            int64_t stk_rel_delta = 0;
            uint64_t first_o_caller_rsp = 0;
            uint64_t first_c_caller_rsp = 0;
            for (size_t i = 0; i < ores.calls.size(); ++i) {
                const auto& oc = ores.calls[i];
                const auto& cc = cres.calls[i];
                if (oc.target_va != cc.target_va) {
                    ok = false; reason = "call_target";
                    detail << "idx=" << i << " orig=0x" << std::hex << oc.target_va << " cand=0x" << cc.target_va;
                    break;
                }
                auto it = arity.find(oc.target_va);
                const uint32_t ni = (it != arity.end()) ? it->second.first : 4u;
                const uint32_t nx = (it != arity.end()) ? it->second.second : 0u;
                const uint64_t oregs[8] = {
                    oc.rcx, oc.rdx, oc.r8, oc.r9,
                    oc.stack_args[0], oc.stack_args[1], oc.stack_args[2], oc.stack_args[3]
                };
                const uint64_t cregs[8] = {
                    cc.rcx, cc.rdx, cc.r8, cc.r9,
                    cc.stack_args[0], cc.stack_args[1], cc.stack_args[2], cc.stack_args[3]
                };
                const bool is_wmasked = ((ni & 0xFF000000u) == 0xCB000000u);
                const uint32_t int_mask = is_wmasked
                    ? 0xFFu
                    : (((ni & 0xFFFF0000u) == 0xCAFE0000u)
                        ? (ni & 0xFFu)
                        : ((ni >= 8u) ? 0xFFu : ((1u << ni) - 1u)));
                for (uint32_t a = 0; a < 8u; ++a) {
                    uint32_t wcode = 4u;
                    if (is_wmasked) {
                        wcode = (ni >> (a * 3u)) & 7u;
                        if (wcode == 0u) continue;
                    } else if ((int_mask & (1u << a)) == 0u) {
                        continue;
                    }
                    if (wcode == 1u) {
                        if ((oregs[a] & 0xFFULL) != (cregs[a] & 0xFFULL)) {
                            ok = false; reason = "call_int_arg";
                            detail << "idx=" << i << " arg=" << a << " u8 orig=0x" << std::hex << (oregs[a] & 0xFFULL) << " cand=0x" << (cregs[a] & 0xFFULL);
                            break;
                        }
                    } else if (wcode == 2u) {
                        if ((oregs[a] & 0xFFFFULL) != (cregs[a] & 0xFFFFULL)) {
                            ok = false; reason = "call_int_arg";
                            detail << "idx=" << i << " arg=" << a << " u16 orig=0x" << std::hex << (oregs[a] & 0xFFFFULL) << " cand=0x" << (cregs[a] & 0xFFFFULL);
                            break;
                        }
                    } else if (wcode == 3u) {
                        if ((oregs[a] & 0xFFFFFFFFULL) != (cregs[a] & 0xFFFFFFFFULL)) {
                            ok = false; reason = "call_int_arg";
                            detail << "idx=" << i << " arg=" << a << " u32 orig=0x" << std::hex << (oregs[a] & 0xFFFFFFFFULL) << " cand=0x" << (cregs[a] & 0xFFFFFFFFULL);
                            break;
                        }
                    } else if (stack_reloc) {
                        const bool o_stk = (g_guest_stack_base + kPageSize <= oregs[a] && oregs[a] < st_orig.guest_rsp_init);
                        const bool c_stk = (g_guest_stack_base + kPageSize <= cregs[a] && cregs[a] < st_cand.guest_rsp_init);
                        if (!o_stk && !c_stk) {
                            if (oregs[a] != cregs[a]) {
                                ok = false; reason = "call_int_arg";
                                detail << "idx=" << i << " arg=" << a << " orig=0x" << std::hex << oregs[a] << " cand=0x" << cregs[a];
                                break;
                            }
                        } else if (o_stk != c_stk) {
                            ok = false; reason = "call_int_arg";
                            detail << "idx=" << i << " arg=" << a << " orig=0x" << std::hex << oregs[a] << " cand=0x" << cregs[a];
                            break;
                        } else {
                            const int64_t d = static_cast<int64_t>(cregs[a]) - static_cast<int64_t>(oregs[a]);
                            const int64_t rel_d =
                                static_cast<int64_t>(cregs[a] - cc.caller_rsp) -
                                static_cast<int64_t>(oregs[a] - oc.caller_rsp);
                            bool depth_changed = false;
                            size_t snap_cmp_limit = SIZE_MAX;
                            if (!has_stk_delta) {
                                has_stk_delta = true;
                                stk_delta = d;
                                stk_rel_delta = rel_d;
                                first_o_caller_rsp = oc.caller_rsp;
                                first_c_caller_rsp = cc.caller_rsp;
                            } else if (d != stk_delta) {
                                depth_changed =
                                    (oc.caller_rsp != first_o_caller_rsp) &&
                                    ((oc.caller_rsp < first_o_caller_rsp) == (cc.caller_rsp < first_c_caller_rsp)) &&
                                    (rel_d == stk_rel_delta);
                                if (!depth_changed) {
                                    ok = false; reason = "call_stack_delta";
                                    detail << "idx=" << i << " arg=" << a << " delta=" << std::dec << d << " expected=" << stk_delta;
                                    break;
                                }
                                if (oc.caller_rsp < first_o_caller_rsp) {
                                    const uint64_t o_drop = first_o_caller_rsp - oc.caller_rsp;
                                    const uint64_t o_base_hi = st_orig.guest_rsp_init - orig_local_hi_delta;
                                    if (o_drop < o_base_hi && oregs[a] < (o_base_hi - o_drop)) {
                                        snap_cmp_limit = static_cast<size_t>((o_base_hi - o_drop) - oregs[a]);
                                    }
                                }
                            }
                            if (depth_changed) { extra_stk_deltas.insert(d); }
                            if (!StackSnapsRelocEqual(
                                    oc.stack_snaps[a],
                                    cc.stack_snaps[a],
                                    st_orig.guest_rsp_init,
                                    st_cand.guest_rsp_init,
                                    d,
                                    oregs[a],
                                    snap_cmp_limit,
                                    stk_delta,
                                    depth_changed)) {
                                ok = false; reason = "call_stack_snap";
                                detail << "idx=" << i << " arg=" << a << " osnap=" << std::dec << oc.stack_snaps[a].size()
                                       << " csnap=" << cc.stack_snaps[a].size();
                                break;
                            }
                        }
                    } else if (oregs[a] != cregs[a]) {
                        ok = false; reason = "call_int_arg";
                        detail << "idx=" << i << " arg=" << a << " orig=0x" << std::hex << oregs[a] << " cand=0x" << cregs[a];
                        break;
                    }
                }
                if (!ok) break;
                const std::array<uint8_t, 16>* oxmms[4] = {&oc.xmm0, &oc.xmm1, &oc.xmm2, &oc.xmm3};
                const std::array<uint8_t, 16>* cxmms[4] = {&cc.xmm0, &cc.xmm1, &cc.xmm2, &cc.xmm3};
                if ((nx & 0xFFFF0000u) == 0xCAFE0000u) {
                    for (uint32_t x = 0; x < 4u; ++x) {
                        const uint32_t xm = (nx >> (x * 2u)) & 3u;
                        if (xm == 0u) continue;
                        if (xm == 1u) {
                            uint32_t ob = 0, cb = 0;
                            std::memcpy(&ob, oxmms[x]->data(), 4);
                            std::memcpy(&cb, cxmms[x]->data(), 4);
                            if (!StrictF32Equal(ob, cb)) {
                                ok = false; reason = "call_xmm_arg";
                                detail << "idx=" << i << " xmm=" << x << " f32 orig=0x" << std::hex << ob << " cand=0x" << cb;
                                break;
                            }
                        } else if (xm == 2u) {
                            uint64_t ob = 0, cb = 0;
                            std::memcpy(&ob, oxmms[x]->data(), 8);
                            std::memcpy(&cb, cxmms[x]->data(), 8);
                            if (!StrictF64Equal(ob, cb)) {
                                ok = false; reason = "call_xmm_arg";
                                detail << "idx=" << i << " xmm=" << x << " f64 orig=0x" << std::hex << ob << " cand=0x" << cb;
                                break;
                            }
                        } else if (*oxmms[x] != *cxmms[x]) {
                            ok = false; reason = "call_xmm_arg";
                            detail << "idx=" << i << " xmm=" << x;
                            break;
                        }
                    }
                } else {
                    for (uint32_t x = 0; x < nx && x < 4u; ++x) {
                        if (*oxmms[x] != *cxmms[x]) {
                            ok = false; reason = "call_xmm_arg";
                            detail << "idx=" << i << " xmm=" << x;
                            break;
                        }
                    }
                }
                if (!ok) break;
            }
        }
    }

    if (reloc_dirty_mem && ok) {
        std::set<uint64_t> dirty_pages;
        for (const auto& kv : ores.dirty_page_final) dirty_pages.insert(kv.first);
        for (const auto& kv : cres.dirty_page_final) dirty_pages.insert(kv.first);
        for (uint64_t va_page : dirty_pages) {
            const auto* op = ores.dirty_page_final.count(va_page)
                ? &ores.dirty_page_final.at(va_page)
                : &cres.dirty_page_init.at(va_page);
            const auto* cp = cres.dirty_page_final.count(va_page)
                ? &cres.dirty_page_final.at(va_page)
                : &ores.dirty_page_init.at(va_page);
            size_t i = 0;
            size_t last_end = 0;
            while (i < kPageSize) {
                if ((*op)[i] == (*cp)[i]) {
                    ++i;
                    continue;
                }
                bool matched = false;
                const size_t min_p = std::max(last_end, (i >= 7) ? (i - 7) : size_t(0));
                const size_t max_p = std::min(size_t(kPageSize - 8), i);
                const size_t aligned_p = i & ~size_t(7);
                std::vector<size_t> cand_ps;
                if (aligned_p >= min_p && aligned_p <= max_p) {
                    cand_ps.push_back(aligned_p);
                }
                for (size_t p = min_p; p <= max_p; ++p) {
                    if (p != aligned_p) cand_ps.push_back(p);
                }
                for (size_t p : cand_ps) {
                    bool prefix_eq = true;
                    for (size_t k = p; k < i; ++k) {
                        if ((*op)[k] != (*cp)[k]) { prefix_eq = false; break; }
                    }
                    if (!prefix_eq) continue;
                    uint64_t ow = 0, cw = 0;
                    std::memcpy(&ow, op->data() + p, 8);
                    std::memcpy(&cw, cp->data() + p, 8);
                    const bool o_stk = (g_guest_stack_base + kPageSize <= ow && ow < st_orig.guest_rsp_init);
                    const bool c_stk = (g_guest_stack_base + kPageSize <= cw && cw < st_cand.guest_rsp_init);
                    if (!o_stk || !c_stk) continue;
                    const int64_t wd = static_cast<int64_t>(cw) - static_cast<int64_t>(ow);
                    const bool delta_ok = (!has_stk_delta) || (wd == stk_delta) || (extra_stk_deltas.count(wd) > 0);
                    if (!delta_ok) continue;
                    if (!has_stk_delta) {
                        has_stk_delta = true;
                        stk_delta = wd;
                    }
                    last_end = p + 8;
                    i = p + 8;
                    matched = true;
                    break;
                }
                if (!matched) {
                    ok = false;
                    reason = "write_set_diff";
                    detail << "page=0x" << std::hex << va_page << " off=0x" << i;
                    break;
                }
            }
            if (!ok) break;
        }
    }

    if (ok) {
        std::cout << "{\"ok\":true}\n" << std::flush;
    } else {
        std::cout << "{\"ok\":false,\"reason\":\"" << reason << "\",\"detail\":\"" << detail.str() << "\"}\n" << std::flush;
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: win64_sandbox <target.exe>\n");
        return 1;
    }
#ifdef __linux__
    alignas(64) static uint8_t g_linux_fake_teb[0x1000]{};
    if (syscall(SYS_arch_prctl, ARCH_SET_GS, g_linux_fake_teb) != 0) {
        std::fprintf(stderr, "FATAL: arch_prctl(ARCH_SET_GS) failed: %s\n", std::strerror(errno));
        return 2;
    }
#endif
    InstallSignalHandlers();
    LoadPEImage(argv[1]);

    // Line-oriented RPC protocol on stdin/stdout
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;

        if (cmd == "PING") {
            std::cout << "{\"ok\":true,\"image_base\":\"0x" << std::hex << g_image_base
                      << "\",\"mock_base\":\"0x" << g_mock_stub_base
                      << "\",\"coff_base\":\"0x" << g_coff_base
                      << "\",\"guest_stack_base\":\"0x" << g_guest_stack_base
                      << "\",\"heap_base\":\"0x" << g_heap_base
                      << "\",\"tls_ptrs_base\":\"0x" << g_tls_ptrs_base
                      << "\",\"tls_block0\":\"0x" << g_tls_block0_base
                      << "\",\"tls_template_len\":" << std::dec << g_tls_template_bytes.size()
                      << "}\n" << std::flush;
        } else if (cmd == "SET_CHKSTK_RVAS") {
            size_t n = 0;
            iss >> n;
            g_chkstk_rvas.clear();
            g_chkstk_rvas.reserve(n);
            std::string h;
            while (g_chkstk_rvas.size() < n && (iss >> h)) {
                g_chkstk_rvas.push_back(ParseHexU64(h));
            }
            std::cout << "{\"ok\":true}\n" << std::flush;
        } else if (cmd == "SET_PREDIRTY") {
            size_t n = 0;
            iss >> n;
            g_extra_predirty_pages.clear();
            g_extra_predirty_pages.reserve(n);
            std::string h;
            while (g_extra_predirty_pages.size() < n && (iss >> h)) {
                g_extra_predirty_pages.push_back(kAlignDown(ParseHexU64(h)));
            }
            std::cout << "{\"ok\":true}\n" << std::flush;
        } else if (cmd == "SET_ORIG_UNALIGNED_SSE") {
            int v = 0;
            iss >> v;
            g_compat_orig_unaligned_sse = (v != 0);
            std::cout << "{\"ok\":true}\n" << std::flush;
        } else if (cmd == "SET_LEGACY_LOW_RO_MAP") {
            int v = 0;
            iss >> v;
#if defined(__linux__)
            if (v != 0 && !g_compat_legacy_low_ro) {
                void* p = mmap(
                    reinterpret_cast<void*>(0x104000000ULL),
                    0x0C000000ULL,
                    PROT_READ,
                    MAP_PRIVATE | MAP_ANON | MAP_FIXED_NOREPLACE,
                    -1,
                    0
                );
                if (p == MAP_FAILED || p != reinterpret_cast<void*>(0x104000000ULL)) {
                    std::cout << "{\"ok\":false,\"error\":\"low_ro_conflict\"}\n" << std::flush;
                    goto next_cmd;
                }
                g_compat_legacy_low_ro = true;
            }
#else
            g_compat_legacy_low_ro = (v != 0);
#endif
            std::cout << "{\"ok\":true}\n" << std::flush;
        } else if (cmd == "QUIT") {
            break;
        } else if (cmd == "CLEAR_COFF") {
            mprotect(reinterpret_cast<void*>(g_coff_base), kCoffMaxSize, PROT_NONE);
            g_coff_writable_regions.clear();
            g_coff_readable_regions.clear();
            g_extra_predirty_pages.clear();
            std::cout << "{\"ok\":true}\n" << std::flush;
        } else if (cmd == "LOAD_COFF") {
            size_t n_sec = 0;
            iss >> n_sec;
            mprotect(reinterpret_cast<void*>(g_coff_base), kCoffMaxSize, PROT_NONE);
            g_coff_writable_regions.clear();
            g_coff_readable_regions.clear();
            g_extra_predirty_pages.clear();
            for (size_t s = 0; s < n_sec; ++s) {
                std::string sline;
                std::getline(std::cin, sline);
                std::istringstream sss(sline);
                std::string va_hex, sz_hex, perm, data_hex;
                sss >> va_hex >> sz_hex >> perm >> data_hex;
                const uint64_t va = ParseHexU64(va_hex);
                const uint64_t sz = kAlignUp(ParseHexU64(sz_hex));
                if (va < g_coff_base || va + sz > g_coff_base + kCoffMaxSize) {
                    std::cout << "{\"ok\":false,\"error\":\"coff_out_of_range\"}\n" << std::flush;
                    goto next_cmd;
                }
                mprotect(reinterpret_cast<void*>(va), sz, PROT_READ | PROT_WRITE);
                std::memset(reinterpret_cast<void*>(va), 0, sz);
                if (data_hex != "-") {
                    auto bytes = HexDecode(data_hex);
                    if (!bytes.empty()) {
                        std::memcpy(reinterpret_cast<void*>(va), bytes.data(),
                                    std::min<size_t>(bytes.size(), static_cast<size_t>(sz)));
                    }
                }
                if (perm == "RX") {
                    mprotect(reinterpret_cast<void*>(va), sz, PROT_READ | PROT_EXEC);
                    sys_icache_invalidate(reinterpret_cast<void*>(va), sz);
                } else if (perm == "RW") {
                    mprotect(reinterpret_cast<void*>(va), sz, PROT_READ);
                    g_coff_writable_regions.push_back(WritableRegion{va, sz});
                } else {
                    mprotect(reinterpret_cast<void*>(va), sz, PROT_READ);
                }
                g_coff_readable_regions.push_back(WritableRegion{va, sz});
            }
            std::cout << "{\"ok\":true}\n" << std::flush;
        } else if (cmd == "CALL") {
            std::string target_hex, mx_or_hex, mx_clr_hex;
            uint32_t timeout_ms = 250;
            size_t n_stack = 0, n_writes = 0, n_mocks = 0, n_reads = 0;
            iss >> target_hex >> timeout_ms >> mx_or_hex >> mx_clr_hex >> n_stack >> n_writes >> n_mocks >> n_reads;

            GuestCallState st{};
            st.target_va = ParseHexU64(target_hex);
            st.guest_rsp_init = g_guest_stack_base + kGuestStackSize - 0x2000ULL;
            st.tls_ptrs_va = g_tls_ptrs_base;
            st.mxcsr_or_mask = static_cast<uint32_t>(ParseHexU64(mx_or_hex));
            st.mxcsr_clear_mask = static_cast<uint32_t>(ParseHexU64(mx_clr_hex));

            std::vector<uint64_t> stack_args;
            std::vector<std::pair<uint64_t, std::vector<uint8_t>>> write_specs;
            std::vector<MockSpecInput> mock_specs;
            std::vector<std::pair<uint64_t, size_t>> reads;
            ParseCallInputs(n_stack, n_writes, n_mocks, n_reads, st, stack_args, write_specs, mock_specs, reads, true);

            g_snap_local_hi = st.guest_rsp_init - 8ULL;
            g_snap_max_bytes = 0;
            const GuestRunCapture cap = RunSingleGuestCall(st, stack_args, write_specs, mock_specs, reads, timeout_ms);
            g_snap_local_hi = 0;

            std::cout << "{\"status\":\"" << cap.status << "\""
                      << ",\"rax\":\"0x" << std::hex << cap.out_rax << "\""
                      << ",\"xmm0\":\"" << HexEncode(cap.out_xmm0.data(), 16) << "\""
                      << ",\"xmm1\":\"" << HexEncode(cap.out_xmm1.data(), 16) << "\""
                      << ",\"mxcsr\":\"0x" << cap.out_mxcsr << "\""
                      << ",\"rsp_ok\":" << (cap.rsp_ok ? "true" : "false")
                      << ",\"gpr_clobber\":" << std::dec << cap.gpr_clobber
                      << ",\"xmm_clobber\":" << cap.xmm_clobber
                      << ",\"fault_sig\":" << cap.fault_sig
                      << ",\"fault_addr\":\"0x" << std::hex << cap.fault_addr << "\""
                      << ",\"fault_rip\":\"0x" << cap.fault_rip << "\""
                      << ",\"buffers\":[";
            for (size_t i = 0; i < cap.read_hexes.size(); ++i) {
                if (i) std::cout << ",";
                std::cout << "\"" << cap.read_hexes[i] << "\"";
            }
            std::cout << "],\"writes\":[";
            for (size_t i = 0; i < cap.dirty_runs.size(); ++i) {
                if (i) std::cout << ",";
                std::cout << "[\"0x" << std::hex << cap.dirty_runs[i].va << "\",\""
                          << HexEncode(cap.dirty_runs[i].bytes.data(), cap.dirty_runs[i].bytes.size()) << "\"]";
            }
            std::cout << "],\"calls\":[";
            for (size_t i = 0; i < cap.calls.size(); ++i) {
                if (i) std::cout << ",";
                const auto& c = cap.calls[i];
                std::cout << "[\"0x" << std::hex << c.target_va << "\",\"0x" << c.rcx
                          << "\",\"0x" << c.rdx << "\",\"0x" << c.r8 << "\",\"0x" << c.r9
                          << "\",\"" << HexEncode(c.xmm0.data(), 16)
                          << "\",\"" << HexEncode(c.xmm1.data(), 16)
                          << "\",\"" << HexEncode(c.xmm2.data(), 16)
                          << "\",\"" << HexEncode(c.xmm3.data(), 16) << "\"]";
            }
            std::cout << "]}\n" << std::dec << std::flush;
        } else if (cmd == "DIFF_PAIR" || cmd == "DIFF_PAIR_STK" || cmd == "DIFF_PAIR_STK_MEM") {
            // DIFF_PAIR         <orig_va_hex> <cand_va_hex> <ret_kind> <timeout_ms> <mxcsr_or_hex> <mxcsr_clear_hex>
            //                   <n_stack> <n_writes> <n_mocks>
            // DIFF_PAIR_STK     <orig_va_hex> <cand_va_hex> <ret_kind> <timeout_ms> <mxcsr_or_hex> <mxcsr_clear_hex>
            //                   <orig_local_hi_delta> <max_snap_bytes> <n_stack> <n_writes> <n_mocks>
            // DIFF_PAIR_STK_MEM same args as DIFF_PAIR_STK; also relocates stack pointers in dirty heap/global memory
            const bool reloc_dirty_mem = (cmd == "DIFF_PAIR_STK_MEM");
            const bool stack_reloc = (cmd == "DIFF_PAIR_STK" || reloc_dirty_mem);
            std::string orig_hex, cand_hex, ret_kind, mx_or_hex, mx_clr_hex;
            uint32_t timeout_ms = 250;
            uint64_t orig_local_hi_delta = 8;
            size_t max_snap_bytes = 0;
            size_t n_stack = 0, n_writes = 0, n_mocks = 0;
            iss >> orig_hex >> cand_hex >> ret_kind >> timeout_ms >> mx_or_hex >> mx_clr_hex;
            if (stack_reloc) {
                iss >> orig_local_hi_delta >> max_snap_bytes;
            }
            iss >> n_stack >> n_writes >> n_mocks;

            GuestCallState st_orig{};
            st_orig.target_va = ParseHexU64(orig_hex);
            st_orig.guest_rsp_init = g_guest_stack_base + kGuestStackSize - 0x2000ULL;
            st_orig.tls_ptrs_va = g_tls_ptrs_base;
            st_orig.mxcsr_or_mask = static_cast<uint32_t>(ParseHexU64(mx_or_hex));
            st_orig.mxcsr_clear_mask = static_cast<uint32_t>(ParseHexU64(mx_clr_hex));

            std::vector<uint64_t> stack_args;
            std::vector<std::pair<uint64_t, std::vector<uint8_t>>> write_specs;
            std::vector<MockSpecInput> mock_specs;
            std::vector<std::pair<uint64_t, size_t>> reads;
            ParseCallInputs(n_stack, n_writes, n_mocks, 0, st_orig, stack_args, write_specs, mock_specs, reads, true);

            GuestCallState st_cand = st_orig;
            st_cand.target_va = ParseHexU64(cand_hex);

            ExecuteAndCompareDiffPair(
                st_orig, st_cand, ret_kind, stack_args, write_specs, mock_specs, reads,
                timeout_ms, stack_reloc, orig_local_hi_delta, max_snap_bytes, reloc_dirty_mem
            );
        }
    next_cmd:
        continue;
    }
    return 0;
}
