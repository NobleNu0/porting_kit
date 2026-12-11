// Single-address-space System V AMD64 execution oracle RPC server (PS4-style ELF targets).
// SysV/ELF counterpart of decomp_kit's win64_sandbox.cpp: the original image and candidate objects share one
// address space, so original and lifted code run against byte-identical memory, TLS and mocked callees.

#include <asm/prctl.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <ucontext.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <csetjmp>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr uint64_t kPageSize       = 0x1000ULL;
constexpr uint64_t kImageBase      = 0x0000000100000000ULL;
constexpr uint64_t kMockStubBase   = 0x0000000106000000ULL;
constexpr uint64_t kMockStubSize   = 0x00010000ULL; // 64 KiB
constexpr uint64_t kObjBase        = 0x0000000107000000ULL;
constexpr uint64_t kObjMaxSize     = 0x01000000ULL; // 16 MiB
constexpr uint64_t kGuestStackBase = 0x0000000109000000ULL;
constexpr uint64_t kGuestStackSize = 0x00100000ULL; // 1 MiB
constexpr uint64_t kHeapBase       = 0x000000010A000000ULL;
constexpr uint64_t kHeapSize       = 0x01000000ULL; // 16 MiB
constexpr uint64_t kTlsBase        = 0x000000010C000000ULL;
constexpr uint64_t kTlsSize        = 0x00010000ULL; // 64 KiB
constexpr uint64_t kTlsFsOffset    = 0x00008000ULL; // guest FS = kTlsBase + 0x8000
constexpr uint64_t kGuestCanary    = 0x595E9FBD94FDA766ULL;

constexpr uint32_t kMaxMockSlots   = 512;
constexpr uint32_t kMockSlotStride = 16;
constexpr size_t   kMaxDirtyPages  = 4096;

constexpr uint64_t kAlignDown(uint64_t x, uint64_t a = kPageSize) noexcept { return x & ~(a - 1ULL); }
constexpr uint64_t kAlignUp(uint64_t x, uint64_t a = kPageSize) noexcept { return (x + a - 1ULL) & ~(a - 1ULL); }

struct WritableRegion {
    uint64_t base;
    uint64_t size;
};

struct DirtyPage {
    uint64_t page_addr;
    uint8_t saved[kPageSize];
};

struct MockAction {
    uint64_t target_va = 0;
    std::vector<uint64_t> ret_rax_seq;
    uint64_t ret_rdx = 0;
    std::vector<std::array<uint8_t, 16>> ret_xmm0_seq;
    std::array<uint8_t, 16> ret_xmm1{};
    uint32_t int_arg_mask = 0x3Fu;
    uint32_t xmm_arg_mask = 0xFFu;
    uint32_t out_write_mask = 0;
    uint32_t out_write_len = 0;
    uint32_t call_count = 0;
};

struct MockTraceEntry {
    uint64_t target_va = 0;
    uint64_t rdi = 0;
    uint64_t rsi = 0;
    uint64_t rdx = 0;
    uint64_t rcx = 0;
    uint64_t r8 = 0;
    uint64_t r9 = 0;
    std::array<std::array<uint8_t, 16>, 8> xmm{};
    std::array<uint64_t, 16> stack_args{};
    uint64_t caller_rsp = 0;
    std::array<std::vector<uint8_t>, 22> stack_snaps{};
};

struct SavedPatch {
    uint64_t va;
    std::array<uint8_t, 5> orig{};
};

struct GuestCallState {
    uint64_t target_va;      // +0
    uint64_t guest_rsp_init; // +8
    uint64_t guest_fs;       // +16
    uint32_t mxcsr_or;       // +24
    uint32_t mxcsr_clear;    // +28
    uint64_t in_rdi;         // +32
    uint64_t in_rsi;         // +40
    uint64_t in_rdx;         // +48
    uint64_t in_rcx;         // +56
    uint64_t in_r8;          // +64
    uint64_t in_r9;          // +72
    uint8_t  in_xmm[8][16];  // +80
    uint64_t out_rax;        // +208
    uint64_t out_rdx;        // +216
    uint64_t out_rsp;        // +224
    uint32_t out_mxcsr;      // +232
    uint32_t gpr_clobber;    // +236
    uint32_t completed;      // +240
    uint32_t pad0;           // +244
    uint8_t  out_xmm0[16];   // +248
    uint8_t  out_xmm1[16];   // +264
    uint64_t host_fs;        // +280
    uint32_t host_mxcsr;     // +288
    uint32_t pad1;           // +292
};
static_assert(offsetof(GuestCallState, target_va) == 0);
static_assert(offsetof(GuestCallState, guest_rsp_init) == 8);
static_assert(offsetof(GuestCallState, guest_fs) == 16);
static_assert(offsetof(GuestCallState, mxcsr_or) == 24);
static_assert(offsetof(GuestCallState, in_rdi) == 32);
static_assert(offsetof(GuestCallState, in_xmm) == 80);
static_assert(offsetof(GuestCallState, out_rax) == 208);
static_assert(offsetof(GuestCallState, out_rdx) == 216);
static_assert(offsetof(GuestCallState, out_rsp) == 224);
static_assert(offsetof(GuestCallState, out_mxcsr) == 232);
static_assert(offsetof(GuestCallState, gpr_clobber) == 236);
static_assert(offsetof(GuestCallState, completed) == 240);
static_assert(offsetof(GuestCallState, out_xmm0) == 248);
static_assert(offsetof(GuestCallState, out_xmm1) == 264);

struct MockFrame {
    uint64_t slot_idx;       // +0
    uint64_t rdi;            // +8
    uint64_t rsi;            // +16
    uint64_t rdx;            // +24
    uint64_t rcx;            // +32
    uint64_t r8;             // +40
    uint64_t r9;             // +48
    uint8_t  xmm[8][16];     // +56
    uint64_t stack_args[16]; // +184
    uint64_t ret_rax;        // +312
    uint64_t ret_rdx;        // +320
    uint8_t  ret_xmm0[16];   // +328
    uint8_t  ret_xmm1[16];   // +344
    uint32_t saved_mxcsr;    // +360
    uint32_t pad0;           // +364
};
static_assert(offsetof(MockFrame, slot_idx) == 0);
static_assert(offsetof(MockFrame, rdi) == 8);
static_assert(offsetof(MockFrame, xmm) == 56);
static_assert(offsetof(MockFrame, stack_args) == 184);
static_assert(offsetof(MockFrame, ret_rax) == 312);
static_assert(offsetof(MockFrame, ret_rdx) == 320);
static_assert(offsetof(MockFrame, ret_xmm0) == 328);
static_assert(offsetof(MockFrame, ret_xmm1) == 344);
static_assert(offsetof(MockFrame, saved_mxcsr) == 360);

static sigjmp_buf g_jmp_buf;
static volatile sig_atomic_t g_in_guest = 0;
static volatile sig_atomic_t g_fault_sig = 0;
static volatile uint64_t g_fault_addr = 0;
static volatile uint64_t g_fault_rip = 0;
static volatile uint64_t g_fault_caller_rip = 0;
static volatile uint64_t g_fault_regs[16]{};
static volatile uint64_t g_guest_tsc = 0x10000000ULL;
// RVA end of the executable PT_LOAD (set by INIT); bounds `int 0x41` / `rdtsc` emulation and text patching.
static uint64_t g_exec_end_rva = 0;

static std::vector<WritableRegion> g_writable_regions;
static std::vector<WritableRegion> g_obj_writable_regions;
static DirtyPage g_dirty_pages[kMaxDirtyPages];
static volatile size_t g_dirty_count = 0;
static std::array<MockAction, kMaxMockSlots> g_mocks;
static std::vector<MockTraceEntry> g_call_trace;
static uint8_t g_altstack_mem[65536];
static std::string g_bin_sha256;
static size_t g_reloc_count = 0;
static bool g_initialized = false;
static uint64_t g_snap_local_hi = 0;

} // namespace

extern "C" {
uint64_t g_sb_host_fs = 0;
uint64_t g_sb_guest_fs = 0;
uint32_t g_sb_host_mxcsr = 0;
uint32_t g_sb_guest_mxcsr = 0;
uint64_t g_sb_host_rsp = 0;
uint64_t g_sb_target_va = 0;
GuestCallState* g_sb_cur_state = nullptr;
uint64_t g_sb_mock_caller_rsp = 0;
uint64_t g_sb_mock_ret_va = 0;
alignas(64) uint8_t g_sb_mock_stack[65536]{};

int sysv_set_fs_base(uint64_t fs_base);
void sysv_mock_common_entry();
void sysv_invoke_guest(GuestCallState* st);

void mock_dispatch_cpp(MockFrame* frame) {
    const uint32_t slot = static_cast<uint32_t>(frame->slot_idx);
    if (slot >= kMaxMockSlots) {
        frame->ret_rax = 0;
        frame->ret_rdx = 0;
        std::memset(frame->ret_xmm0, 0, 16);
        std::memset(frame->ret_xmm1, 0, 16);
        return;
    }
    MockAction& act = g_mocks[slot];
    MockTraceEntry te{};
    te.target_va = act.target_va;
    te.rdi = frame->rdi;
    te.rsi = frame->rsi;
    te.rdx = frame->rdx;
    te.rcx = frame->rcx;
    te.r8  = frame->r8;
    te.r9  = frame->r9;
    for (int i = 0; i < 8; ++i) {
        std::memcpy(te.xmm[i].data(), frame->xmm[i], 16);
    }
    for (int i = 0; i < 16; ++i) {
        te.stack_args[i] = frame->stack_args[i];
    }
    te.caller_rsp = g_sb_mock_caller_rsp;

    const uint32_t ci = act.call_count++;
    const uint64_t args22[22] = {
        frame->rdi, frame->rsi, frame->rdx, frame->rcx, frame->r8, frame->r9,
        frame->stack_args[0], frame->stack_args[1], frame->stack_args[2], frame->stack_args[3],
        frame->stack_args[4], frame->stack_args[5], frame->stack_args[6], frame->stack_args[7],
        frame->stack_args[8], frame->stack_args[9], frame->stack_args[10], frame->stack_args[11],
        frame->stack_args[12], frame->stack_args[13], frame->stack_args[14], frame->stack_args[15]
    };
    const uint64_t lo = kGuestStackBase + kPageSize;
    const uint64_t hi = g_snap_local_hi ? g_snap_local_hi : (g_sb_cur_state ? g_sb_cur_state->guest_rsp_init : 0);
    if (hi > lo) {
        for (int a = 0; a < 22; ++a) {
            if (args22[a] >= lo && args22[a] < hi) {
                const size_t slen = std::min<size_t>(64, static_cast<size_t>(hi - args22[a]));
                te.stack_snaps[a].resize(slen);
                std::memcpy(te.stack_snaps[a].data(), reinterpret_cast<const void*>(args22[a]), slen);
            }
        }
        if ((act.out_write_mask & 0x3FFFFFu) != 0u && act.out_write_len > 0u) {
            const bool ptr_fill = (act.out_write_mask & 0x80000000u) != 0u;
            const uint64_t fill_ptr = kHeapBase + 0x021000ULL + (static_cast<uint64_t>(ci & 3u) * 0x10000ULL);
            for (int a = 0; a < 22; ++a) {
                if ((act.out_write_mask & (1u << a)) != 0u && args22[a] >= lo && args22[a] < hi) {
                    const size_t avail = static_cast<size_t>(hi - args22[a]);
                    const size_t wlen = std::min<size_t>(act.out_write_len, avail);
                    uint8_t* dst = reinterpret_cast<uint8_t*>(args22[a]);
                    if (ptr_fill && wlen >= 8) {
                        for (size_t k = 0; k + 8 <= wlen; k += 8) {
                            std::memcpy(dst + k, &fill_ptr, 8);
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
    if (g_call_trace.size() < 4096) {
        g_call_trace.push_back(std::move(te));
    }

    if (!act.ret_rax_seq.empty()) {
        frame->ret_rax = act.ret_rax_seq[std::min<size_t>(ci, act.ret_rax_seq.size() - 1)];
    } else {
        frame->ret_rax = 0;
    }
    frame->ret_rdx = act.ret_rdx;
    if (!act.ret_xmm0_seq.empty()) {
        const auto& xv = act.ret_xmm0_seq[std::min<size_t>(ci, act.ret_xmm0_seq.size() - 1)];
        std::memcpy(frame->ret_xmm0, xv.data(), 16);
    } else {
        std::memset(frame->ret_xmm0, 0, 16);
    }
    std::memcpy(frame->ret_xmm1, act.ret_xmm1.data(), 16);
}

} // extern "C"

namespace {

inline void RawSetFs(uint64_t val) noexcept {
    register uint64_t r_rax asm("rax") = SYS_arch_prctl;
    register uint64_t r_rdi asm("rdi") = ARCH_SET_FS;
    register uint64_t r_rsi asm("rsi") = val;
    asm volatile("syscall" : "+r"(r_rax) : "r"(r_rdi), "r"(r_rsi) : "rcx", "r11", "memory");
}

bool IsInWritableRegion(uint64_t page_addr) noexcept {
    for (const auto& r : g_writable_regions) {
        if (page_addr >= r.base && page_addr + kPageSize <= r.base + r.size) return true;
    }
    for (const auto& r : g_obj_writable_regions) {
        if (page_addr >= r.base && page_addr + kPageSize <= r.base + r.size) return true;
    }
    return false;
}

bool IsInGuestStackPage(uint64_t page_addr) noexcept {
    return page_addr >= kGuestStackBase + kPageSize &&
           page_addr + kPageSize <= kGuestStackBase + kGuestStackSize - kPageSize;
}

bool IsAlreadyDirty(uint64_t page_addr) noexcept {
    const size_t n = g_dirty_count;
    for (size_t i = 0; i < n; ++i) {
        if (g_dirty_pages[i].page_addr == page_addr) return true;
    }
    return false;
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

void SandboxSigHandler(int sig, siginfo_t* si, void* uctx) {
    // CRITICAL: restore host FS immediately before touching any glibc/C++ state
    RawSetFs(g_sb_host_fs);
    if (!g_in_guest) {
        std::signal(sig, SIG_DFL);
        std::raise(sig);
        return;
    }

    if (sig == SIGSEGV && si != nullptr && uctx != nullptr) {
        auto* uc = reinterpret_cast<ucontext_t*>(uctx);
        const uint64_t err = static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_ERR]);
        const uint64_t addr = reinterpret_cast<uint64_t>(si->si_addr);
        const uint64_t rip = static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_RIP]);
        if (rip >= kImageBase && rip + 2ULL <= kImageBase + g_exec_end_rva) {
            const auto* ip = reinterpret_cast<const uint8_t*>(rip);
            // Treat PS4 `int 0x41` (`cd 41` debugbreak) identically to lifted `svm::int_stub(0x41)` no-op.
            if (ip[0] == 0xCDu && ip[1] == 0x41u) {
                uc->uc_mcontext.gregs[REG_RIP] = static_cast<greg_t>(rip + 2ULL);
                RawSetFs(g_sb_guest_fs);
                return;
            }
        }
        if (err == 0ULL && addr == 0ULL &&
            ((rip >= kImageBase && rip < kImageBase + g_exec_end_rva) ||
             (rip >= kObjBase && rip < kObjBase + kObjMaxSize - 4ULL))) {
            const auto* ip = reinterpret_cast<const uint8_t*>(rip);
            if (ip[0] == 0x0Fu && ip[1] == 0x31u) {
                g_guest_tsc += 100ULL;
                uc->uc_mcontext.gregs[REG_RAX] = static_cast<greg_t>(g_guest_tsc & 0xFFFFFFFFULL);
                uc->uc_mcontext.gregs[REG_RDX] = static_cast<greg_t>(g_guest_tsc >> 32);
                uc->uc_mcontext.gregs[REG_RIP] = static_cast<greg_t>(rip + 2ULL);
                RawSetFs(g_sb_guest_fs);
                return;
            }
            if (ip[0] == 0x0Fu && ip[1] == 0x01u && ip[2] == 0xF9u) {
                g_guest_tsc += 100ULL;
                uc->uc_mcontext.gregs[REG_RAX] = static_cast<greg_t>(g_guest_tsc & 0xFFFFFFFFULL);
                uc->uc_mcontext.gregs[REG_RDX] = static_cast<greg_t>(g_guest_tsc >> 32);
                uc->uc_mcontext.gregs[REG_RCX] = 0;
                uc->uc_mcontext.gregs[REG_RIP] = static_cast<greg_t>(rip + 3ULL);
                RawSetFs(g_sb_guest_fs);
                return;
            }
        }
        if ((err & 2ULL) != 0ULL && EnsureWritableAndDirty(kAlignDown(addr))) {
            RawSetFs(g_sb_guest_fs);
            return;
        }
        g_fault_rip = static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_RIP]);
        g_fault_addr = addr;
    } else if (uctx != nullptr) {
        auto* uc = reinterpret_cast<ucontext_t*>(uctx);
        g_fault_rip = static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_RIP]);
        g_fault_addr = (si != nullptr) ? reinterpret_cast<uint64_t>(si->si_addr) : 0ULL;
    }

    if (uctx != nullptr) {
        auto* uc = reinterpret_cast<ucontext_t*>(uctx);
        static constexpr int kRegMap[16] = {
            REG_RAX, REG_RBX, REG_RCX, REG_RDX, REG_RSI, REG_RDI, REG_RBP, REG_RSP,
            REG_R8,  REG_R9,  REG_R10, REG_R11, REG_R12, REG_R13, REG_R14, REG_R15,
        };
        for (int ri = 0; ri < 16; ++ri) {
            g_fault_regs[ri] = static_cast<uint64_t>(uc->uc_mcontext.gregs[kRegMap[ri]]);
        }
        const uint64_t frsp = g_fault_regs[7];
        const uint64_t stk_lo = kGuestStackBase + kPageSize;
        const uint64_t stk_hi = kGuestStackBase + kGuestStackSize - kPageSize;
        uint64_t caller_rip = 0;
        if (frsp >= stk_lo && frsp + 8ULL <= stk_hi) {
            std::memcpy(&caller_rip, reinterpret_cast<const void*>(frsp), 8);
        }
        g_fault_caller_rip = caller_rip;
    } else {
        g_fault_caller_rip = 0;
        for (int ri = 0; ri < 16; ++ri) g_fault_regs[ri] = 0;
    }

    g_fault_sig = sig;
    g_in_guest = 0;
    siglongjmp(g_jmp_buf, sig);
}

void InstallSignals() {
    stack_t ss{};
    ss.ss_sp = g_altstack_mem;
    ss.ss_size = sizeof(g_altstack_mem);
    sigaltstack(&ss, nullptr);

    struct sigaction sa{};
    sa.sa_sigaction = SandboxSigHandler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_NODEFER;
    sigaction(SIGSEGV, &sa, nullptr);
    sigaction(SIGBUS,  &sa, nullptr);
    sigaction(SIGILL,  &sa, nullptr);
    sigaction(SIGFPE,  &sa, nullptr);
    sigaction(SIGTRAP, &sa, nullptr);
    sigaction(SIGALRM, &sa, nullptr);
}

void* MapFixed(uint64_t va, size_t sz, int prot) {
    void* p = mmap(reinterpret_cast<void*>(va), sz, prot,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (p == MAP_FAILED) {
        std::fprintf(stderr, "FATAL: mmap MAP_FIXED_NOREPLACE failed at 0x%llx (%zu bytes)\n",
                     static_cast<unsigned long long>(va), sz);
        std::exit(2);
    }
    return p;
}

template <typename T>
T ReadLe(const uint8_t* p) noexcept {
    T v{};
    std::memcpy(&v, p, sizeof(T));
    return v;
}

std::string ComputeSha256(const uint8_t* data, size_t len) {
    static constexpr uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    auto rotr = [](uint32_t x, unsigned n) noexcept { return (x >> n) | (x << (32 - n)); };
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    const size_t rem = len % 64;
    const size_t pad_len = (rem < 56) ? (56 - rem) : (120 - rem);
    const size_t total = len + pad_len + 8;
    auto getb = [&](size_t idx) -> uint8_t {
        if (idx < len) return data[idx];
        if (idx == len) return 0x80u;
        if (idx >= total - 8) {
            const uint64_t bl = static_cast<uint64_t>(len) * 8ULL;
            return static_cast<uint8_t>((bl >> ((total - 1 - idx) * 8)) & 0xFFu);
        }
        return 0;
    };
    uint32_t w[64]{};
    for (size_t off = 0; off < total; off += 64) {
        for (int i = 0; i < 16; ++i) {
            const size_t b = off + static_cast<size_t>(i) * 4;
            w[i] = (uint32_t(getb(b)) << 24) | (uint32_t(getb(b + 1)) << 16) |
                   (uint32_t(getb(b + 2)) << 8) | uint32_t(getb(b + 3));
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            out[static_cast<size_t>(i * 8 + j)] = kHex[(h[i] >> ((7 - j) * 4)) & 0xFu];
        }
    }
    return out;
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
    std::string out(len * 2, '0');
    for (size_t i = 0; i < len; ++i) {
        out[i * 2] = kHex[data[i] >> 4];
        out[i * 2 + 1] = kHex[data[i] & 0xFu];
    }
    return out;
}

uint64_t ParseHexU64(const std::string& s) {
    return std::stoull(s, nullptr, 16);
}

bool InitImage(const std::string& elf_path, std::string* err) {
    std::ifstream ifs(elf_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        *err = "cannot open elf";
        return false;
    }
    const std::streamsize fsz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> raw(static_cast<size_t>(fsz));
    if (!ifs.read(reinterpret_cast<char*>(raw.data()), fsz)) {
        *err = "read error";
        return false;
    }
    if (raw.size() < 64 || std::memcmp(raw.data(), "\x7F" "ELF", 4) != 0) {
        *err = "bad ELF magic";
        return false;
    }
    g_bin_sha256 = ComputeSha256(raw.data(), raw.size());

    const uint64_t e_phoff = ReadLe<uint64_t>(raw.data() + 32);
    const uint16_t e_phentsize = ReadLe<uint16_t>(raw.data() + 54);
    const uint16_t e_phnum = ReadLe<uint16_t>(raw.data() + 56);

    struct Phdr { uint32_t type, flags; uint64_t off, va, paddr, filesz, memsz, align; };
    std::vector<Phdr> loads;
    Phdr dyn_ph{}, dynlib_ph{};
    bool has_dyn = false, has_dynlib = false;
    uint64_t max_va = 0;

    for (uint16_t i = 0; i < e_phnum; ++i) {
        const size_t o = static_cast<size_t>(e_phoff + i * e_phentsize);
        Phdr p{};
        p.type = ReadLe<uint32_t>(raw.data() + o);
        p.flags = ReadLe<uint32_t>(raw.data() + o + 4);
        p.off = ReadLe<uint64_t>(raw.data() + o + 8);
        p.va = ReadLe<uint64_t>(raw.data() + o + 16);
        p.paddr = ReadLe<uint64_t>(raw.data() + o + 24);
        p.filesz = ReadLe<uint64_t>(raw.data() + o + 32);
        p.memsz = ReadLe<uint64_t>(raw.data() + o + 40);
        p.align = ReadLe<uint64_t>(raw.data() + o + 48);
        if (p.type == 1) {
            loads.push_back(p);
            if (p.va + p.memsz > max_va) max_va = p.va + p.memsz;
            if ((p.flags & 1u) != 0u && p.va + p.memsz > g_exec_end_rva) g_exec_end_rva = p.va + p.memsz;
        } else if (p.type == 2) {
            dyn_ph = p; has_dyn = true;
        } else if (p.type == 0x61000000u) {
            dynlib_ph = p; has_dynlib = true;
        }
    }
    if (loads.empty()) {
        *err = "missing PT_LOAD";
        return false;
    }

    const size_t map_sz = kAlignUp(max_va);
    MapFixed(kImageBase, map_sz, PROT_READ | PROT_WRITE);
    for (const auto& p : loads) {
        std::memcpy(reinterpret_cast<void*>(kImageBase + p.va), raw.data() + p.off, p.filesz);
    }

    // Apply R_X86_64_RELATIVE (type 8). PS4 images keep RELA in PT_SCE_DYNLIBDATA (DT_SCE_RELA/RELASZ are
    // offsets into it); standard ELF shared objects use DT_RELA (a vaddr) / DT_RELASZ.
    uint64_t sce_rela_off = 0, sce_relasz = 0, std_rela_va = 0, std_relasz = 0;
    if (has_dyn) {
        for (size_t pos = dyn_ph.off; pos + 16 <= dyn_ph.off + dyn_ph.filesz; pos += 16) {
            uint64_t tag = ReadLe<uint64_t>(raw.data() + pos);
            uint64_t val = ReadLe<uint64_t>(raw.data() + pos + 8);
            if (tag == 0) break;
            if (tag == 0x6100002FULL) sce_rela_off = val;   // DT_SCE_RELA
            if (tag == 0x61000031ULL) sce_relasz = val;     // DT_SCE_RELASZ
            if (tag == 7ULL) std_rela_va = val;             // DT_RELA
            if (tag == 8ULL) std_relasz = val;              // DT_RELASZ
        }
    }
    uint64_t rela_file = 0, relasz = 0;
    if (has_dynlib && sce_relasz != 0) {
        rela_file = dynlib_ph.off + sce_rela_off;
        relasz = sce_relasz;
    } else if (std_relasz != 0) {
        for (const auto& p : loads) {
            if (std_rela_va >= p.va && std_rela_va + std_relasz <= p.va + p.filesz) {
                rela_file = p.off + (std_rela_va - p.va);
                relasz = std_relasz;
                break;
            }
        }
    }
    if (rela_file + relasz > raw.size()) relasz = 0;
    const size_t n_rela = static_cast<size_t>(relasz / 24);
    size_t applied = 0;
    for (size_t i = 0; i < n_rela; ++i) {
        const size_t eo = static_cast<size_t>(rela_file + i * 24);
        const uint64_t r_off = ReadLe<uint64_t>(raw.data() + eo);
        const uint64_t r_info = ReadLe<uint64_t>(raw.data() + eo + 8);
        const int64_t r_add = ReadLe<int64_t>(raw.data() + eo + 16);
        if ((r_info & 0xFFFFFFFFULL) == 8ULL) {
            const uint64_t val = static_cast<uint64_t>(static_cast<int64_t>(kImageBase) + r_add);
            std::memcpy(reinterpret_cast<void*>(kImageBase + r_off), &val, 8);
            ++applied;
        }
    }
    g_reloc_count = applied;

    // Set segment protections: PT_LOAD[0] -> RX, PT_LOAD[1] -> initially PROT_READ (tracked via dirty pages!)
    g_writable_regions.clear();
    for (const auto& p : loads) {
        const uint64_t ps = kAlignDown(kImageBase + p.va);
        const uint64_t pe = kAlignUp(kImageBase + p.va + p.memsz);
        if (p.flags & 2u) {
            mprotect(reinterpret_cast<void*>(ps), pe - ps, PROT_READ);
            g_writable_regions.push_back(WritableRegion{ps, pe - ps});
        } else {
            int prot = ((p.flags & 4u) ? PROT_READ : 0) | ((p.flags & 1u) ? PROT_EXEC : 0);
            mprotect(reinterpret_cast<void*>(ps), pe - ps, prot);
        }
    }

    // Map heap (PROT_READ tracked), TLS block (fs:[0x28] canary, PROT_READ tracked), mock stubs, obj arena, stack
    MapFixed(kHeapBase, kHeapSize, PROT_READ);
    g_writable_regions.push_back(WritableRegion{kHeapBase, kHeapSize});

    MapFixed(kTlsBase, kTlsSize, PROT_READ | PROT_WRITE);
    const uint64_t fs_ptr = kTlsBase + kTlsFsOffset;
    const uint64_t canary = kGuestCanary;
    std::memcpy(reinterpret_cast<void*>(fs_ptr), &fs_ptr, 8);
    std::memcpy(reinterpret_cast<void*>(fs_ptr + 0x28ULL), &canary, 8);
    mprotect(reinterpret_cast<void*>(kTlsBase), kTlsSize, PROT_READ);
    g_writable_regions.push_back(WritableRegion{kTlsBase, kTlsSize});

    // Build 256 16-byte mock dispatch stubs: `movl $i, %r11d; jmp qword ptr [rip + rel32]`
    uint8_t* ms = static_cast<uint8_t*>(MapFixed(kMockStubBase, kMockStubSize, PROT_READ | PROT_WRITE));
    const uint64_t common_va = reinterpret_cast<uint64_t>(&sysv_mock_common_entry);
    const uint64_t ptr_va = kMockStubBase + 0xF000ULL;
    std::memcpy(ms + 0xF000ULL, &common_va, 8);
    for (uint32_t i = 0; i < kMaxMockSlots; ++i) {
        uint8_t* p = ms + i * kMockSlotStride;
        const uint64_t stub_va = kMockStubBase + i * kMockSlotStride;
        // 41 BB <imm32> = mov r11d, i
        p[0] = 0x41u; p[1] = 0xBBu;
        std::memcpy(p + 2, &i, 4);
        // FF 25 <rel32> = jmp qword ptr [rip + rel32]
        p[6] = 0xFFu; p[7] = 0x25u;
        const int32_t rel32 = static_cast<int32_t>(static_cast<int64_t>(ptr_va) - static_cast<int64_t>(stub_va + 12));
        std::memcpy(p + 8, &rel32, 4);
        std::memset(p + 12, 0xCC, 4);
    }
    mprotect(ms, kMockStubSize, PROT_READ | PROT_EXEC);

    MapFixed(kObjBase, kObjMaxSize, PROT_NONE);

    MapFixed(kGuestStackBase, kGuestStackSize, PROT_READ | PROT_WRITE);
    mprotect(reinterpret_cast<void*>(kGuestStackBase), kPageSize, PROT_NONE);
    mprotect(reinterpret_cast<void*>(kGuestStackBase + kGuestStackSize - kPageSize), kPageSize, PROT_NONE);

    g_initialized = true;
    return true;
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

struct DirtyRun {
    uint64_t va;
    std::vector<uint8_t> bytes;
};

struct RunCapture {
    std::string status = "ok";
    uint64_t out_rax = 0;
    uint64_t out_rdx = 0;
    uint64_t out_rsp = 0;
    uint32_t out_mxcsr = 0;
    bool rsp_ok = false;
    uint32_t gpr_clobber = 0;
    int fault_sig = 0;
    uint64_t fault_addr = 0;
    uint64_t fault_rip = 0;
    uint64_t fault_caller_rip = 0;
    std::array<uint64_t, 16> fault_regs{};
    std::array<uint8_t, 16> out_xmm0{};
    std::array<uint8_t, 16> out_xmm1{};
    std::vector<DirtyRun> dirty_runs;
    std::vector<MockTraceEntry> calls;
};

struct MockSpec {
    uint32_t slot = 0;
    uint64_t target_va = 0;
    std::vector<uint64_t> ret_rax_seq;
    uint64_t ret_rdx = 0;
    std::vector<std::array<uint8_t, 16>> ret_xmm0_seq;
    std::array<uint8_t, 16> ret_xmm1{};
    bool patch_text = true;
    uint32_t int_arg_mask = 0x3Fu;
    uint32_t xmm_arg_mask = 0xFFu;
    uint32_t out_write_mask = 0;
    uint32_t out_write_len = 0;
};

void CollectDirtyRuns(std::vector<DirtyRun>& out, const std::vector<std::pair<uint64_t, uint64_t>>& ignore_spans) {
    // Sort dirty pages by VA and extract minimal non-zero diff runs (ignoring guest pre-writes if needed? No, track ALL guest mutations!)
    std::vector<size_t> order(g_dirty_count);
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [](size_t a, size_t b) {
        return g_dirty_pages[a].page_addr < g_dirty_pages[b].page_addr;
    });

    (void)ignore_spans;
    for (size_t idx : order) {
        const uint64_t pg = g_dirty_pages[idx].page_addr;
        const uint8_t* cur = reinterpret_cast<const uint8_t*>(pg);
        const uint8_t* old = g_dirty_pages[idx].saved;
        size_t pos = 0;
        while (pos < kPageSize) {
            if (cur[pos] == old[pos]) {
                ++pos;
                continue;
            }
            size_t end = pos + 1;
            while (end < kPageSize && cur[end] != old[end]) {
                ++end;
            }
            if (!out.empty() && out.back().va + out.back().bytes.size() == pg + pos) {
                out.back().bytes.insert(out.back().bytes.end(), cur + pos, cur + end);
            } else {
                DirtyRun dr;
                dr.va = pg + pos;
                dr.bytes.assign(cur + pos, cur + end);
                out.push_back(std::move(dr));
            }
            pos = end;
        }
    }
}

RunCapture RunSingleGuest(
    GuestCallState st,
    const std::vector<uint64_t>& stack_args,
    const std::vector<std::pair<uint64_t, std::vector<uint8_t>>>& mem_writes,
    const std::vector<MockSpec>& mocks,
    uint32_t timeout_ms,
    uint64_t local_hi_delta = 0) {

    RunCapture cap;
    g_dirty_count = 0;
    g_call_trace.clear();
    g_snap_local_hi = (st.guest_rsp_init > local_hi_delta)
        ? (st.guest_rsp_init - local_hi_delta)
        : st.guest_rsp_init;

    // Clear usable guest stack around rsp_init (64 KiB window)
    std::memset(reinterpret_cast<void*>(st.guest_rsp_init - 0xE000ULL), 0, 0xF000ULL);
    for (size_t i = 0; i < stack_args.size(); ++i) {
        std::memcpy(reinterpret_cast<void*>(st.guest_rsp_init + i * 8ULL), &stack_args[i], 8);
    }

    // Apply initial input memory writes using temporary RW (NOT recorded as guest dirty writes!)
    struct SavedTempWrite { uint64_t va; std::vector<uint8_t> orig; uint64_t pg_s; uint64_t pg_e; };
    std::vector<SavedTempWrite> saved_writes;
    for (const auto& [va, bytes] : mem_writes) {
        if (bytes.empty()) continue;
        SavedTempWrite sw;
        sw.va = va;
        sw.pg_s = kAlignDown(va);
        sw.pg_e = kAlignUp(va + bytes.size());
        mprotect(reinterpret_cast<void*>(sw.pg_s), sw.pg_e - sw.pg_s, PROT_READ | PROT_WRITE);
        sw.orig.resize(bytes.size());
        std::memcpy(sw.orig.data(), reinterpret_cast<const void*>(va), bytes.size());
        std::memcpy(reinterpret_cast<void*>(va), bytes.data(), bytes.size());
        if (!IsInGuestStackPage(sw.pg_s)) {
            mprotect(reinterpret_cast<void*>(sw.pg_s), sw.pg_e - sw.pg_s, PROT_READ);
        }
        saved_writes.push_back(std::move(sw));
    }

    // Setup mocks & patch original target VAs with 5-byte `jmp rel32` if patch_text && target is inside kImageBase
    for (uint32_t i = 0; i < kMaxMockSlots; ++i) g_mocks[i] = MockAction{};
    std::vector<SavedPatch> patches;
    for (const auto& m : mocks) {
        if (m.slot >= kMaxMockSlots) continue;
        g_mocks[m.slot].target_va = m.target_va;
        g_mocks[m.slot].ret_rax_seq = m.ret_rax_seq;
        g_mocks[m.slot].ret_rdx = m.ret_rdx;
        g_mocks[m.slot].ret_xmm0_seq = m.ret_xmm0_seq;
        g_mocks[m.slot].ret_xmm1 = m.ret_xmm1;
        g_mocks[m.slot].int_arg_mask = m.int_arg_mask;
        g_mocks[m.slot].xmm_arg_mask = m.xmm_arg_mask;
        g_mocks[m.slot].out_write_mask = m.out_write_mask;
        g_mocks[m.slot].out_write_len = m.out_write_len;
        g_mocks[m.slot].call_count = 0;

        if (m.patch_text && m.target_va != st.target_va &&
            m.target_va >= kImageBase && m.target_va < kImageBase + g_exec_end_rva) {
            const uint64_t stub_va = kMockStubBase + m.slot * kMockSlotStride;
            SavedPatch sp{};
            sp.va = m.target_va;
            std::memcpy(sp.orig.data(), reinterpret_cast<const void*>(m.target_va), 5);
            const uint64_t ps = kAlignDown(m.target_va);
            const uint64_t pe = kAlignUp(m.target_va + 5);
            mprotect(reinterpret_cast<void*>(ps), pe - ps, PROT_READ | PROT_WRITE | PROT_EXEC);
            uint8_t jmp[5];
            jmp[0] = 0xE9u;
            const int32_t rel32 = static_cast<int32_t>(static_cast<int64_t>(stub_va) - static_cast<int64_t>(m.target_va + 5));
            std::memcpy(jmp + 1, &rel32, 4);
            std::memcpy(reinterpret_cast<void*>(m.target_va), jmp, 5);
            mprotect(reinterpret_cast<void*>(ps), pe - ps, PROT_READ | PROT_EXEC);
            patches.push_back(sp);
        }
    }

    struct itimerval itv{};
    itv.it_value.tv_sec = timeout_ms / 1000u;
    itv.it_value.tv_usec = (timeout_ms % 1000u) * 1000u;

    g_fault_sig = 0;
    g_fault_addr = 0;
    g_fault_rip = 0;
    g_fault_caller_rip = 0;
    g_guest_tsc = 0x10000000ULL;
    g_in_guest = 1;

    if (sigsetjmp(g_jmp_buf, 1) == 0) {
        setitimer(ITIMER_REAL, &itv, nullptr);
        prctl(PR_SET_TSC, PR_TSC_SIGSEGV, 0, 0, 0);
        sysv_invoke_guest(&st);
        g_in_guest = 0;
        prctl(PR_SET_TSC, PR_TSC_ENABLE, 0, 0, 0);
        struct itimerval zero{};
        setitimer(ITIMER_REAL, &zero, nullptr);
    } else {
        struct itimerval zero{};
        setitimer(ITIMER_REAL, &zero, nullptr);
        prctl(PR_SET_TSC, PR_TSC_ENABLE, 0, 0, 0);
        cap.status = (g_fault_sig == SIGALRM) ? "timeout" : "fault";
        cap.fault_sig = g_fault_sig;
        cap.fault_addr = g_fault_addr;
        cap.fault_rip = g_fault_rip;
        cap.fault_caller_rip = g_fault_caller_rip;
        for (int ri = 0; ri < 16; ++ri) cap.fault_regs[ri] = g_fault_regs[ri];
    }

    // Restore patches
    for (const auto& sp : patches) {
        const uint64_t ps = kAlignDown(sp.va);
        const uint64_t pe = kAlignUp(sp.va + 5);
        mprotect(reinterpret_cast<void*>(ps), pe - ps, PROT_READ | PROT_WRITE | PROT_EXEC);
        std::memcpy(reinterpret_cast<void*>(sp.va), sp.orig.data(), 5);
        mprotect(reinterpret_cast<void*>(ps), pe - ps, PROT_READ | PROT_EXEC);
    }

    if (cap.status == "ok" && st.completed != 1) {
        cap.status = "incomplete";
    }
    cap.out_rax = st.out_rax;
    cap.out_rdx = st.out_rdx;
    cap.out_rsp = st.out_rsp;
    cap.out_mxcsr = st.out_mxcsr;
    cap.rsp_ok = (st.out_rsp == st.guest_rsp_init);
    cap.gpr_clobber = st.gpr_clobber;
    std::memcpy(cap.out_xmm0.data(), st.out_xmm0, 16);
    std::memcpy(cap.out_xmm1.data(), st.out_xmm1, 16);
    cap.calls = g_call_trace;

    if (cap.status == "ok") {
        CollectDirtyRuns(cap.dirty_runs, {});
    }
    RestoreDirtyPages();

    // Restore pre-write regions back to original values
    for (auto it = saved_writes.rbegin(); it != saved_writes.rend(); ++it) {
        mprotect(reinterpret_cast<void*>(it->pg_s), it->pg_e - it->pg_s, PROT_READ | PROT_WRITE);
        std::memcpy(reinterpret_cast<void*>(it->va), it->orig.data(), it->orig.size());
        if (!IsInGuestStackPage(it->pg_s)) {
            mprotect(reinterpret_cast<void*>(it->pg_s), it->pg_e - it->pg_s, PROT_READ);
        }
    }

    return cap;
}

void PrintRunJson(std::ostream& os, const RunCapture& cap, bool compact_writes = false) {
    os << "{\"status\":\"" << cap.status << "\""
       << ",\"rax\":\"0x" << std::hex << cap.out_rax << "\""
       << ",\"rdx\":\"0x" << cap.out_rdx << "\""
       << ",\"xmm0\":\"" << HexEncode(cap.out_xmm0.data(), 16) << "\""
       << ",\"xmm1\":\"" << HexEncode(cap.out_xmm1.data(), 16) << "\""
       << ",\"mxcsr\":\"0x" << cap.out_mxcsr << "\""
       << ",\"rsp_ok\":" << (cap.rsp_ok ? "true" : "false")
       << ",\"gpr_clobber\":" << std::dec << cap.gpr_clobber
       << ",\"fault_sig\":" << cap.fault_sig
       << ",\"fault_addr\":\"0x" << std::hex << cap.fault_addr << "\""
       << ",\"fault_rip\":\"0x" << cap.fault_rip << "\"";
    if (cap.fault_sig != 0) {
        os << ",\"fault_caller_rip\":\"0x" << std::hex << cap.fault_caller_rip << "\""
           << ",\"fault_regs\":[";
        for (int ri = 0; ri < 16; ++ri) {
            if (ri) os << ",";
            os << "\"0x" << std::hex << cap.fault_regs[ri] << "\"";
        }
        os << "]";
    }
    const size_t w_limit = compact_writes ? std::min<size_t>(cap.dirty_runs.size(), 16) : cap.dirty_runs.size();
    os << ",\"writes\":[";
    for (size_t i = 0; i < w_limit; ++i) {
        if (i) os << ",";
        const size_t blen = compact_writes
            ? std::min<size_t>(cap.dirty_runs[i].bytes.size(), 256)
            : cap.dirty_runs[i].bytes.size();
        os << "[\"0x" << std::hex << cap.dirty_runs[i].va << "\",\""
           << HexEncode(cap.dirty_runs[i].bytes.data(), blen) << "\"]";
    }
    const size_t c_start = (cap.status != "ok" && cap.calls.size() > 16) ? (cap.calls.size() - 16) : 0;
    os << "],\"calls\":[";
    for (size_t i = c_start; i < cap.calls.size(); ++i) {
        if (i > c_start) os << ",";
        const auto& c = cap.calls[i];
        os << "[\"0x" << std::hex << c.target_va << "\",\"0x" << c.rdi
           << "\",\"0x" << c.rsi << "\",\"0x" << c.rdx << "\",\"0x" << c.rcx
           << "\",\"0x" << c.r8 << "\",\"0x" << c.r9 << "\""
           << ",\"" << HexEncode(c.xmm[0].data(), 16) << "\""
           << ",\"" << HexEncode(c.xmm[1].data(), 16) << "\""
           << ",\"" << HexEncode(c.xmm[2].data(), 16) << "\""
           << ",\"" << HexEncode(c.xmm[3].data(), 16) << "\"]";
    }
    os << "]}" << std::dec;
}

inline bool IsCalleeSavedEntrySentinel(uint64_t v) noexcept {
    return v == 0x1111111122222222ULL || v == 0x2222222233333333ULL ||
           v == 0x5555555566666666ULL || v == 0x6666666677777777ULL ||
           v == 0x7777777788888888ULL || v == 0x8888888899999999ULL;
}

bool StackSnapsRelocEqual(
    const std::vector<uint8_t>& osnap,
    const std::vector<uint8_t>& csnap,
    int64_t stk_delta,
    uint64_t o_ptr,
    size_t max_cmp_bytes = 32,
    int64_t alt_stk_delta = 0,
    bool has_alt_delta = false,
    std::string* diff_detail = nullptr) noexcept {

    const size_t cmp_len = std::min(max_cmp_bytes, std::min(osnap.size(), csnap.size()));
    if (cmp_len == 0) return true;
    if (std::memcmp(osnap.data(), csnap.data(), cmp_len) == 0) return true;

    const uint64_t stk_lo = kGuestStackBase + kPageSize;
    const uint64_t stk_hi = kGuestStackBase + kGuestStackSize - kPageSize;
    auto set_byte_detail = [&](size_t off, uint8_t ob, uint8_t cb) {
        if (!diff_detail) return;
        std::ostringstream ds;
        ds << " off=" << off << " ob=0x" << std::hex << static_cast<unsigned>(ob)
           << " cb=0x" << static_cast<unsigned>(cb);
        *diff_detail = ds.str();
    };
    size_t i = 0;
    while (i < cmp_len) {
        if (osnap[i] == csnap[i]) {
            ++i;
            continue;
        }
        const size_t rem = static_cast<size_t>((o_ptr + i) & 7ULL);
        if (i < rem) {
            set_byte_detail(i, osnap[i], csnap[i]);
            return false;
        }
        const size_t p = i - rem;
        if (p + 8 > cmp_len) {
            set_byte_detail(i, osnap[i], csnap[i]);
            return false;
        }
        uint64_t ow = 0, cw = 0;
        std::memcpy(&ow, osnap.data() + p, 8);
        std::memcpy(&cw, csnap.data() + p, 8);
        const bool ok_main = (ow >= stk_lo && ow < stk_hi && cw >= stk_lo && cw < stk_hi &&
                              static_cast<int64_t>(cw) - static_cast<int64_t>(ow) == stk_delta);
        const bool ok_alt = (has_alt_delta && ow >= stk_lo && ow < stk_hi && cw >= stk_lo && cw < stk_hi &&
                             static_cast<int64_t>(cw) - static_cast<int64_t>(ow) == alt_stk_delta);
        const bool ok_sentinel = (cw == 0ULL && IsCalleeSavedEntrySentinel(ow));
        if (!ok_main && !ok_alt && !ok_sentinel) {
            if (diff_detail) {
                std::ostringstream ds;
                ds << " off=" << p << " ow=0x" << std::hex << ow << " cw=0x" << cw;
                *diff_detail = ds.str();
            }
            return false;
        }
        i = p + 8;
    }
    return true;
}

bool CompareOutputs(
    const RunCapture& orig,
    const RunCapture& cand,
    const std::vector<MockSpec>& mocks,
    uint64_t orig_rsp_init,
    uint64_t cand_rsp_init,
    uint64_t orig_local_hi_delta,
    uint64_t orig_frame_size,
    const std::string& ret_kind,
    std::string* reason,
    std::string* detail = nullptr) {

    std::ostringstream dss;
    auto finish = [&](const char* rsn) -> bool {
        *reason = rsn;
        if (detail) *detail = dss.str();
        return false;
    };

    if (orig.status != "ok") { *reason = "orig_" + orig.status; return false; }
    if (cand.status != "ok") { *reason = "cand_" + cand.status; return false; }
    if (!orig.rsp_ok) return finish("orig_rsp_mismatch");
    if (!cand.rsp_ok) return finish("cand_rsp_mismatch");
    if (orig.gpr_clobber != 0) return finish("orig_gpr_clobber");
    if (cand.gpr_clobber != 0) return finish("cand_gpr_clobber");

    if (ret_kind == "i64" || ret_kind == "u64" || ret_kind == "ptr") {
        if (orig.out_rax != cand.out_rax) { dss << "orig=0x" << std::hex << orig.out_rax << " cand=0x" << cand.out_rax; return finish("ret_rax_mismatch"); }
    } else if (ret_kind == "i32" || ret_kind == "u32") {
        if ((orig.out_rax & 0xFFFFFFFFULL) != (cand.out_rax & 0xFFFFFFFFULL)) { dss << "orig=0x" << std::hex << (orig.out_rax & 0xFFFFFFFFULL) << " cand=0x" << (cand.out_rax & 0xFFFFFFFFULL); return finish("ret_eax_mismatch"); }
    } else if (ret_kind == "i16" || ret_kind == "u16") {
        if ((orig.out_rax & 0xFFFFULL) != (cand.out_rax & 0xFFFFULL)) return finish("ret_ax_mismatch");
    } else if (ret_kind == "i8" || ret_kind == "u8" || ret_kind == "bool") {
        if ((orig.out_rax & 0xFFULL) != (cand.out_rax & 0xFFULL)) return finish("ret_al_mismatch");
    } else if (ret_kind == "f32") {
        if (std::memcmp(orig.out_xmm0.data(), cand.out_xmm0.data(), 4) != 0) return finish("ret_f32_mismatch");
    } else if (ret_kind == "f64") {
        if (std::memcmp(orig.out_xmm0.data(), cand.out_xmm0.data(), 8) != 0) return finish("ret_f64_mismatch");
    } else if (ret_kind == "xmm") {
        if (orig.out_xmm0 != cand.out_xmm0) return finish("ret_xmm0_mismatch");
    } else if (ret_kind == "xmm2") {
        if (std::memcmp(orig.out_xmm0.data(), cand.out_xmm0.data(), 8) != 0 ||
            std::memcmp(orig.out_xmm1.data(), cand.out_xmm1.data(), 8) != 0) {
            return finish("ret_xmm2_mismatch");
        }
    } else if (ret_kind == "i128") {
        if (orig.out_rax != cand.out_rax || orig.out_rdx != cand.out_rdx) return finish("ret_i128_mismatch");
    } else if (ret_kind == "void") {
        // No return register check
    }

    if (orig.dirty_runs.size() != cand.dirty_runs.size()) {
        dss << "orig=" << orig.dirty_runs.size() << " cand=" << cand.dirty_runs.size();
        return finish("dirty_run_count_mismatch");
    }
    for (size_t i = 0; i < orig.dirty_runs.size(); ++i) {
        if (orig.dirty_runs[i].va != cand.dirty_runs[i].va ||
            orig.dirty_runs[i].bytes != cand.dirty_runs[i].bytes) {
            dss << "idx=" << i << " ova=0x" << std::hex << orig.dirty_runs[i].va << " cva=0x" << cand.dirty_runs[i].va;
            return finish("dirty_mem_mismatch");
        }
    }
    if (orig.calls.size() != cand.calls.size()) {
        dss << "orig=" << orig.calls.size() << " cand=" << cand.calls.size();
        return finish("mock_call_count_mismatch");
    }

    const uint64_t stk_lo = kGuestStackBase + kPageSize;
    bool has_stk_delta = false;
    int64_t stk_delta = 0;
    int64_t stk_rel_delta = 0;
    uint64_t first_o_caller_rsp = 0;
    uint64_t first_c_caller_rsp = 0;

    for (size_t i = 0; i < orig.calls.size(); ++i) {
        const auto& a = orig.calls[i];
        const auto& b = cand.calls[i];
        if (a.target_va != b.target_va) {
            dss << "call=" << i << " orig=0x" << std::hex << a.target_va << " cand=0x" << b.target_va;
            return finish("mock_call_args_mismatch");
        }
        uint32_t imask = 0x3Fu;
        uint32_t xmask = 0xFFu;
        for (const auto& ms : mocks) {
            if (ms.target_va == a.target_va) {
                imask = ms.int_arg_mask;
                xmask = ms.xmm_arg_mask;
                break;
            }
        }
        for (uint32_t x = 0; x < 8u; ++x) {
            if ((xmask & (1u << x)) != 0u && a.xmm[x] != b.xmm[x]) {
                dss << "call=" << i << " xmm=" << x;
                return finish("mock_call_args_mismatch");
            }
        }
        const uint64_t ra[22] = {
            a.rdi, a.rsi, a.rdx, a.rcx, a.r8, a.r9,
            a.stack_args[0], a.stack_args[1], a.stack_args[2], a.stack_args[3],
            a.stack_args[4], a.stack_args[5], a.stack_args[6], a.stack_args[7],
            a.stack_args[8], a.stack_args[9], a.stack_args[10], a.stack_args[11],
            a.stack_args[12], a.stack_args[13], a.stack_args[14], a.stack_args[15]
        };
        const uint64_t rb[22] = {
            b.rdi, b.rsi, b.rdx, b.rcx, b.r8, b.r9,
            b.stack_args[0], b.stack_args[1], b.stack_args[2], b.stack_args[3],
            b.stack_args[4], b.stack_args[5], b.stack_args[6], b.stack_args[7],
            b.stack_args[8], b.stack_args[9], b.stack_args[10], b.stack_args[11],
            b.stack_args[12], b.stack_args[13], b.stack_args[14], b.stack_args[15]
        };
        for (int k = 0; k < 22; ++k) {
            if ((imask & (1u << k)) == 0u) continue;
            const uint64_t oa = ra[k];
            const uint64_t ob = rb[k];
            const bool o_stk = (stk_lo <= oa && oa < orig_rsp_init);
            const bool c_stk = (stk_lo <= ob && ob < cand_rsp_init);
            if (!o_stk && !c_stk) {
                if (oa != ob) {
                    dss << "call=" << i << " arg=" << k << " orig=0x" << std::hex << oa << " cand=0x" << ob;
                    return finish("mock_call_args_mismatch");
                }
            } else if (o_stk != c_stk) {
                dss << "call=" << i << " arg=" << k << " stk_mismatch orig=0x" << std::hex << oa << " cand=0x" << ob;
                return finish("mock_call_args_mismatch");
            } else {
                const int64_t d = static_cast<int64_t>(ob) - static_cast<int64_t>(oa);
                const int64_t rel_d =
                    static_cast<int64_t>(ob - b.caller_rsp) -
                    static_cast<int64_t>(oa - a.caller_rsp);
                bool depth_changed = false;
                size_t snap_cmp_limit = 32;
                uint64_t frame_top = orig_rsp_init;
                if (orig_frame_size > orig_local_hi_delta && oa < orig_rsp_init) {
                    const uint64_t k = (orig_rsp_init - 1ULL - oa) / orig_frame_size;
                    if (k * orig_frame_size < orig_rsp_init) {
                        frame_top = orig_rsp_init - k * orig_frame_size;
                    }
                }
                if (orig_local_hi_delta > 0 && frame_top > orig_local_hi_delta) {
                    const uint64_t f_local_hi = frame_top - orig_local_hi_delta;
                    if (oa < f_local_hi) {
                        snap_cmp_limit = std::min<size_t>(snap_cmp_limit, static_cast<size_t>(f_local_hi - oa));
                    }
                }
                if (!has_stk_delta) {
                    has_stk_delta = true;
                    stk_delta = d;
                    stk_rel_delta = rel_d;
                    first_o_caller_rsp = a.caller_rsp;
                    first_c_caller_rsp = b.caller_rsp;
                } else if (d != stk_delta) {
                    depth_changed =
                        (a.caller_rsp != first_o_caller_rsp) &&
                        ((a.caller_rsp < first_o_caller_rsp) == (b.caller_rsp < first_c_caller_rsp)) &&
                        (rel_d == stk_rel_delta);
                    if (!depth_changed) {
                        dss << "call=" << i << " arg=" << k << " d=" << std::dec << d << " stk_delta=" << stk_delta << " oc=" << std::hex << a.caller_rsp << " fc=" << first_o_caller_rsp << " rel=" << std::dec << rel_d << " srel=" << stk_rel_delta;
                        return finish("mock_call_args_mismatch");
                    }
                    if (a.caller_rsp < first_o_caller_rsp && orig_rsp_init > orig_local_hi_delta) {
                        const uint64_t o_drop = first_o_caller_rsp - a.caller_rsp;
                        const uint64_t o_base_hi = orig_rsp_init - orig_local_hi_delta;
                        if (o_drop < o_base_hi && oa < (o_base_hi - o_drop)) {
                            snap_cmp_limit = std::min<size_t>(snap_cmp_limit, static_cast<size_t>((o_base_hi - o_drop) - oa));
                        }
                    }
                }
                std::string snap_detail;
                if (!StackSnapsRelocEqual(a.stack_snaps[k], b.stack_snaps[k], d, oa, snap_cmp_limit, stk_delta, depth_changed, &snap_detail)) {
                    dss << "call=" << i << " arg=" << k << " osz=" << a.stack_snaps[k].size() << " csz=" << b.stack_snaps[k].size() << snap_detail;
                    return finish("mock_call_stack_arg_mismatch");
                }
            }
        }
    }
    *reason = "ok";
    if (detail) *detail = "";
    return true;
}

void ReadCallBody(
    size_t n_stack, size_t n_writes, size_t n_mocks,
    GuestCallState& st,
    std::vector<uint64_t>& stack_args,
    std::vector<std::pair<uint64_t, std::vector<uint8_t>>>& writes,
    std::vector<MockSpec>& mocks) {

    std::string line;
    if (std::getline(std::cin, line)) {
        std::istringstream rs(line);
        std::string kw, h_rdi, h_rsi, h_rdx, h_rcx, h_r8, h_r9;
        rs >> kw >> h_rdi >> h_rsi >> h_rdx >> h_rcx >> h_r8 >> h_r9;
        st.in_rdi = ParseHexU64(h_rdi);
        st.in_rsi = ParseHexU64(h_rsi);
        st.in_rdx = ParseHexU64(h_rdx);
        st.in_rcx = ParseHexU64(h_rcx);
        st.in_r8  = ParseHexU64(h_r8);
        st.in_r9  = ParseHexU64(h_r9);
        for (int i = 0; i < 8; ++i) {
            std::string hx;
            if (rs >> hx) {
                auto b = HexDecode(hx);
                if (b.size() >= 16) std::memcpy(st.in_xmm[i], b.data(), 16);
            }
        }
    }

    stack_args.resize(n_stack);
    for (size_t i = 0; i < n_stack; ++i) {
        std::getline(std::cin, line);
        stack_args[i] = ParseHexU64(line);
    }

    writes.resize(n_writes);
    for (size_t i = 0; i < n_writes; ++i) {
        std::getline(std::cin, line);
        std::istringstream ws(line);
        std::string va_s, hex_s;
        ws >> va_s >> hex_s;
        writes[i] = {ParseHexU64(va_s), HexDecode(hex_s)};
    }

    mocks.resize(n_mocks);
    for (size_t i = 0; i < n_mocks; ++i) {
        std::getline(std::cin, line);
        std::istringstream ms(line);
        std::string t_s, rax_s, rdx_s, x0_s, x1_s;
        ms >> mocks[i].slot >> t_s >> rax_s >> rdx_s >> x0_s >> x1_s;
        mocks[i].target_va = ParseHexU64(t_s);
        const uint64_t single_rax = ParseHexU64(rax_s);
        mocks[i].ret_rdx = ParseHexU64(rdx_s);
        auto b0 = HexDecode(x0_s);
        auto b1 = HexDecode(x1_s);
        std::array<uint8_t, 16> xa0{};
        if (b0.size() >= 16) std::memcpy(xa0.data(), b0.data(), 16);
        mocks[i].ret_xmm0_seq = {xa0};
        if (b1.size() >= 16) std::memcpy(mocks[i].ret_xmm1.data(), b1.data(), 16);

        int pt = 1;
        std::string im_s, xm_s, owm_s;
        uint32_t owl = 0;
        size_t n_rseq = 0;
        if (ms >> pt >> im_s >> xm_s >> owm_s >> owl >> n_rseq) {
            mocks[i].patch_text = (pt != 0);
            mocks[i].int_arg_mask = static_cast<uint32_t>(ParseHexU64(im_s));
            mocks[i].xmm_arg_mask = static_cast<uint32_t>(ParseHexU64(xm_s));
            mocks[i].out_write_mask = static_cast<uint32_t>(ParseHexU64(owm_s));
            mocks[i].out_write_len = owl;
            if (n_rseq > 0) {
                mocks[i].ret_rax_seq.reserve(n_rseq);
                for (size_t j = 0; j < n_rseq; ++j) {
                    std::string rxh;
                    ms >> rxh;
                    mocks[i].ret_rax_seq.push_back(ParseHexU64(rxh));
                }
            } else {
                mocks[i].ret_rax_seq = {single_rax};
            }
        } else {
            mocks[i].ret_rax_seq = {single_rax};
        }
    }
}

} // namespace

int main() {
    if (syscall(SYS_arch_prctl, ARCH_GET_FS, &g_sb_host_fs) != 0) {
        std::fprintf(stderr, "FATAL: ARCH_GET_FS failed\n");
        return 1;
    }
    InstallSignals();

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;
        if (cmd == "QUIT") {
            std::cout << "{\"ok\":true}\n" << std::flush;
            break;
        } else if (cmd == "INIT") {
            std::string path = line.substr(4);
            size_t first = path.find_first_not_of(" \t");
            if (first != std::string::npos) path = path.substr(first);
            std::string err;
            if (!InitImage(path, &err)) {
                std::cout << "{\"ok\":false,\"error\":\"" << err << "\"}\n" << std::flush;
            } else {
                std::cout << "{\"ok\":true,\"base\":\"0x" << std::hex << kImageBase
                          << "\",\"obj_base\":\"0x" << kObjBase
                          << "\",\"heap_base\":\"0x" << kHeapBase
                          << "\",\"stack_base\":\"0x" << kGuestStackBase
                          << "\",\"tls_fs\":\"0x" << (kTlsBase + kTlsFsOffset)
                          << "\",\"relocs\":" << std::dec << g_reloc_count
                          << ",\"sha256\":\"" << g_bin_sha256 << "\"}\n" << std::flush;
            }
        } else if (cmd == "WRITE_STATIC") {
            std::string va_s, hex_s;
            iss >> va_s >> hex_s;
            const uint64_t va = ParseHexU64(va_s);
            auto bytes = HexDecode(hex_s);
            const uint64_t ps = kAlignDown(va);
            const uint64_t pe = kAlignUp(va + bytes.size());
            mprotect(reinterpret_cast<void*>(ps), pe - ps, PROT_READ | PROT_WRITE);
            std::memcpy(reinterpret_cast<void*>(va), bytes.data(), bytes.size());
            mprotect(reinterpret_cast<void*>(ps), pe - ps, PROT_READ);
            std::cout << "{\"ok\":true}\n" << std::flush;
        } else if (cmd == "RESET_OBJ") {
            mprotect(reinterpret_cast<void*>(kObjBase), kObjMaxSize, PROT_NONE);
            g_obj_writable_regions.clear();
            std::cout << "{\"ok\":true}\n" << std::flush;
        } else if (cmd == "LOAD_OBJ") {
            std::string off_s, sz_s, hex_s;
            int prot_flags = 0;
            iss >> off_s >> sz_s >> prot_flags >> hex_s;
            const uint64_t va = kObjBase + ParseHexU64(off_s);
            const uint64_t sz = ParseHexU64(sz_s);
            auto bytes = HexDecode(hex_s);
            const uint64_t ps = kAlignDown(va);
            const uint64_t pe = kAlignUp(va + sz);
            mprotect(reinterpret_cast<void*>(ps), pe - ps, PROT_READ | PROT_WRITE);
            std::memset(reinterpret_cast<void*>(va), 0, sz);
            if (!bytes.empty()) {
                std::memcpy(reinterpret_cast<void*>(va), bytes.data(), std::min<size_t>(bytes.size(), sz));
            }
            int prot = PROT_READ;
            if (prot_flags & 1) prot |= PROT_EXEC;
            if (prot_flags & 2) {
                // Keep tracked as PROT_READ for dirty-page diffing!
                g_obj_writable_regions.push_back(WritableRegion{ps, pe - ps});
            } else {
                mprotect(reinterpret_cast<void*>(ps), pe - ps, prot);
            }
            std::cout << "{\"ok\":true,\"va\":\"0x" << std::hex << va << "\"}\n" << std::dec << std::flush;
        } else if (cmd == "CALL_SINGLE") {
            std::string va_s, mor_s, mclr_s;
            uint32_t timeout_ms = 25;
            size_t n_stack = 0, n_writes = 0, n_mocks = 0;
            iss >> va_s >> timeout_ms >> mor_s >> mclr_s >> n_stack >> n_writes >> n_mocks;

            GuestCallState st{};
            st.target_va = ParseHexU64(va_s);
            st.guest_rsp_init = kGuestStackBase + kGuestStackSize - 0x2000ULL;
            st.guest_fs = kTlsBase + kTlsFsOffset;
            st.mxcsr_or = static_cast<uint32_t>(ParseHexU64(mor_s));
            st.mxcsr_clear = static_cast<uint32_t>(ParseHexU64(mclr_s));

            std::vector<uint64_t> stack_args;
            std::vector<std::pair<uint64_t, std::vector<uint8_t>>> writes;
            std::vector<MockSpec> mocks;
            ReadCallBody(n_stack, n_writes, n_mocks, st, stack_args, writes, mocks);
            RunCapture cap = RunSingleGuest(st, stack_args, writes, mocks, timeout_ms);
            PrintRunJson(std::cout, cap);
            std::cout << "\n" << std::flush;
        } else if (cmd == "DIFF_PAIR") {
            std::string orig_s, cand_s, ret_kind, mor_s, mclr_s;
            uint32_t timeout_ms = 25;
            size_t n_stack = 0, n_writes = 0, n_mocks = 0;
            uint64_t orig_local_hi_delta = 0;
            uint64_t orig_frame_size = 0;
            iss >> orig_s >> cand_s >> ret_kind >> timeout_ms >> mor_s >> mclr_s >> n_stack >> n_writes >> n_mocks;
            if (iss >> orig_local_hi_delta) {
                if (iss >> orig_frame_size) {
                    // parsed optional orig_local_hi_delta and orig_frame_size
                }
            }

            GuestCallState st_orig{};
            st_orig.target_va = ParseHexU64(orig_s);
            st_orig.guest_rsp_init = kGuestStackBase + kGuestStackSize - 0x2000ULL;
            st_orig.guest_fs = kTlsBase + kTlsFsOffset;
            st_orig.mxcsr_or = static_cast<uint32_t>(ParseHexU64(mor_s));
            st_orig.mxcsr_clear = static_cast<uint32_t>(ParseHexU64(mclr_s));

            std::vector<uint64_t> stack_args;
            std::vector<std::pair<uint64_t, std::vector<uint8_t>>> writes;
            std::vector<MockSpec> mocks;
            ReadCallBody(n_stack, n_writes, n_mocks, st_orig, stack_args, writes, mocks);

            GuestCallState st_cand = st_orig;
            st_cand.target_va = ParseHexU64(cand_s);

            RunCapture cap_o = RunSingleGuest(st_orig, stack_args, writes, mocks, timeout_ms, orig_local_hi_delta);
            RunCapture cap_c;
            if (cap_o.status == "ok") {
                cap_c = RunSingleGuest(st_cand, stack_args, writes, mocks, timeout_ms, 0);
            } else {
                cap_c.status = "skipped";
            }

            std::string reason, detail;
            const bool match = CompareOutputs(
                cap_o, cap_c, mocks,
                st_orig.guest_rsp_init, st_cand.guest_rsp_init, orig_local_hi_delta, orig_frame_size,
                ret_kind, &reason, &detail);
            std::cout << "{\"match\":" << (match ? "true" : "false")
                      << ",\"reason\":\"" << reason << "\""
                      << ",\"detail\":\"" << detail << "\""
                      << ",\"orig\":";
            PrintRunJson(std::cout, cap_o, true);
            std::cout << ",\"cand\":";
            PrintRunJson(std::cout, cap_c, true);
            std::cout << "}\n" << std::flush;
        } else {
            std::cout << "{\"ok\":false,\"error\":\"unknown command\"}\n" << std::flush;
        }
    }
    return 0;
}
