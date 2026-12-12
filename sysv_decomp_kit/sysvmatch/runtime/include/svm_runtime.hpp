#pragma once

// Freestanding C++20 runtime helpers for lifted SysV-AMD64 functions (sysvmatch).
// Designed for compilation with:
//   clang++ -std=c++20 -O2 -ffp-contract=off -march=btver2 -fPIC
//           -fno-exceptions -fno-rtti -fno-stack-protector -fno-asynchronous-unwind-tables
//           -Wall -Wextra -Werror

#include <bit>
#include <cstdint>
#include <cstring>

#if defined(__aarch64__) || defined(_M_ARM64)
#  define SVM_ARCH_ARM64 1
#  define SVM_ARCH_X86_64 0
#elif defined(__x86_64__) || defined(_M_X64)
#  define SVM_ARCH_ARM64 0
#  define SVM_ARCH_X86_64 1
#else
#  error "Unsupported target architecture for the sysvmatch C++20 runtime"
#endif

#if SVM_ARCH_X86_64 && !defined(SVM_FORCE_PORTABLE_SIMD)
#  include <immintrin.h>
#else
#  ifndef SIMDE_ENABLE_NATIVE_ALIASES
#    define SIMDE_ENABLE_NATIVE_ALIASES 1
#  endif
#  if defined(SVM_FORCE_PORTABLE_SIMD) && !defined(SIMDE_NO_NATIVE)
#    define SIMDE_NO_NATIVE 1
#  endif
#  include <cmath>
#  include <simde/x86/avx.h>
#  include <simde/x86/f16c.h>
#  include <simde/x86/fma.h>
#endif

#if defined(_WIN32) && SVM_ARCH_X86_64
#  define SVM_SYSV_ABI __attribute__((sysv_abi))
extern "C" uint32_t g_svm_win_teb_tls_offset;
#else
#  define SVM_SYSV_ABI
#endif

#if defined(__clang__)
#define SVM_MUSTTAIL [[clang::musttail]]
#else
#define SVM_MUSTTAIL
#endif

// ---- Lift faults ----------------------------------------------------------------------------------------------
// Where the original code would crash, or control reaches something the lift cannot follow, lifted code calls
// SVM_LIFT_FAULT(kind, guest_va, value). By default that is __builtin_trap(), so the sandbox and plain builds
// need no extra symbol. Corpus builds define SVM_NAMED_FAULTS and link the handler in svm_fault.hpp, which names
// the fault and the guest address before aborting. Kinds are listed in docs/FORMATS.md ("Lift faults").
inline constexpr uint32_t SVM_FAULT_TRAP_INSN = 1u;   // int3 / ud2 / int n in the original code
inline constexpr uint32_t SVM_FAULT_SWITCH = 2u;      // jump-table target outside the recovered cases (value: rva)
inline constexpr uint32_t SVM_FAULT_ALLOCA = 3u;      // dynamic stack allocation past the alloca zone (value: rsp)
inline constexpr uint32_t SVM_FAULT_MISSING_FN = 4u;  // call to a guest function that has no C++ body
inline constexpr uint32_t SVM_FAULT_NORETURN = 5u;    // reached a call the original never returns from
#if defined(SVM_NAMED_FAULTS)
extern "C" [[noreturn]] void svm_lift_fault(uint32_t kind, uint64_t guest_va, uint64_t value);
#  define SVM_LIFT_FAULT(kind, guest_va, value) svm_lift_fault((kind), (guest_va), static_cast<uint64_t>(value))
#else
#  define SVM_LIFT_FAULT(kind, guest_va, value) __builtin_trap()
#endif

extern "C" uint8_t __svm_va_00000000[];

namespace svm {

struct Ret128 {
    uint64_t rax;
    uint64_t rdx;
};

struct RetXmm2 {
    double x0;
    double x1;
};

[[gnu::always_inline]] inline uint64_t va(uint64_t rva) noexcept {
#ifdef SVM_FIXED_IMAGE_BASE
    return static_cast<uint64_t>(SVM_FIXED_IMAGE_BASE) + rva;
#else
    return reinterpret_cast<uint64_t>(__svm_va_00000000) + rva;
#endif
}

template <typename T>
[[gnu::always_inline]] inline T rd(uint64_t addr) noexcept {
    T val{};
    std::memcpy(&val, reinterpret_cast<const void*>(addr), sizeof(T));
    return val;
}

template <typename T>
[[gnu::always_inline]] inline void wr(uint64_t addr, T val) noexcept {
    std::memcpy(reinterpret_cast<void*>(addr), &val, sizeof(T));
}

[[gnu::always_inline]] inline uint64_t fs_base() noexcept {
#if SVM_ARCH_X86_64 && !defined(SVM_FORCE_PORTABLE_RUNTIME)
#if defined(_WIN32)
    uint64_t base = 0;
    const uint64_t off = static_cast<uint64_t>(g_svm_win_teb_tls_offset);
    asm("movq %%gs:(%1), %0" : "=r"(base) : "r"(off));
    return base;
#else
    uint64_t base = 0;
    asm("movq %%fs:0, %0" : "=r"(base));
    return base;
#endif
#else
    struct PortableGuestTcb {
        alignas(64) uint8_t buf[0x1000]{};
        bool init = false;
    };
    thread_local PortableGuestTcb tls_tcb{};
    uint8_t* tcb = &tls_tcb.buf[0x800];
    if (!tls_tcb.init) {
        const uint64_t self_va = reinterpret_cast<uint64_t>(tcb);
        const uint64_t canary = 0x5952414E41435342ULL;  // "BSCANARY": any nonzero stack-guard value
        std::memcpy(tcb, &self_va, sizeof(self_va));
        std::memcpy(tcb + 0x28, &canary, sizeof(canary));
        tls_tcb.init = true;
    }
    return reinterpret_cast<uint64_t>(tcb);
#endif
}

[[gnu::always_inline]] inline uint64_t set_lo8(uint64_t dst, uint64_t val) noexcept {
#if SVM_ARCH_X86_64 && !defined(SVM_FORCE_PORTABLE_RUNTIME)
    // Use register-level partial write so LLVM 21 X86 ISel does not fold (dst & ~0xff) | rd8() into movzbl.
    const uint64_t b = val & 0xFFULL;
    __asm__("movb %b[v], %b[d]" : [d] "+r"(dst) : [v] "r"(b));
    return dst;
#else
    return (dst & ~0xFFULL) | (val & 0xFFULL);
#endif
}

[[gnu::always_inline]] inline uint64_t set_hi8(uint64_t dst, uint64_t val) noexcept {
#if SVM_ARCH_X86_64 && !defined(SVM_FORCE_PORTABLE_RUNTIME)
    const uint8_t b = static_cast<uint8_t>(val);
    __asm__("movb %[v], %h[d]" : [d] "+Q"(dst) : [v] "Q"(b));
    return dst;
#else
    return (dst & ~0xFF00ULL) | ((val & 0xFFULL) << 8);
#endif
}

[[gnu::always_inline]] inline uint64_t set_lo16(uint64_t dst, uint64_t val) noexcept {
#if SVM_ARCH_X86_64 && !defined(SVM_FORCE_PORTABLE_RUNTIME)
    // Use register-level partial write so LLVM 21 X86 ISel does not fold (dst & ~0xffff) | rd16() into movzwl.
    const uint64_t w = val & 0xFFFFULL;
    __asm__("movw %w[v], %w[d]" : [d] "+r"(dst) : [v] "r"(w));
    return dst;
#else
    return (dst & ~0xFFFFULL) | (val & 0xFFFFULL);
#endif
}

struct CpuidRes {
    uint32_t eax;
    uint32_t ebx;
    uint32_t ecx;
    uint32_t edx;
};

[[gnu::always_inline]] inline CpuidRes cpuid(uint32_t leaf, uint32_t subleaf = 0) noexcept {
#if SVM_ARCH_X86_64 && !defined(SVM_FORCE_PORTABLE_RUNTIME)
    CpuidRes r{};
    __asm__ volatile("cpuid"
                     : "=a"(r.eax), "=b"(r.ebx), "=c"(r.ecx), "=d"(r.edx)
                     : "a"(leaf), "c"(subleaf));
    return r;
#else
    if (leaf == 0u) return {0x0Du, 0x68747541u, 0x444D4163u, 0x69746E65u}; // AuthenticAMD
    if (leaf == 1u) return {0x00700F01u, 0x00080800u, 0x16D8220Bu, 0x178BFBFFu}; // Jaguar SSE4.2/AVX/F16C
    if (leaf == 7u && subleaf == 0u) return {0u, 0x00000008u, 0u, 0u};        // BMI1
    if (leaf == 0x80000000u) return {0x8000001Eu, 0x68747541u, 0x444D4163u, 0x69746E65u};
    if (leaf == 0x80000001u) return {0x00700F01u, 0u, 0x004001FFu, 0x2FD3FBFFu};
    if (leaf == 0x80000008u) return {0x00003028u, 0u, 0x00000007u, 0u};
    return {0u, 0u, 0u, 0u};
#endif
}

template <typename T>
[[gnu::always_inline]] inline T atomic_xchg(uint64_t addr, T val) noexcept {
    return __atomic_exchange_n(reinterpret_cast<T*>(addr), val, __ATOMIC_SEQ_CST);
}

template <typename T>
[[gnu::always_inline]] inline T atomic_fetch_add(uint64_t addr, T val) noexcept {
    return __atomic_fetch_add(reinterpret_cast<T*>(addr), val, __ATOMIC_SEQ_CST);
}

template <typename T>
[[gnu::always_inline]] inline T atomic_fetch_sub(uint64_t addr, T val) noexcept {
    return __atomic_fetch_sub(reinterpret_cast<T*>(addr), val, __ATOMIC_SEQ_CST);
}

template <typename T>
[[gnu::always_inline]] inline T atomic_fetch_and(uint64_t addr, T val) noexcept {
    return __atomic_fetch_and(reinterpret_cast<T*>(addr), val, __ATOMIC_SEQ_CST);
}

template <typename T>
[[gnu::always_inline]] inline T atomic_fetch_or(uint64_t addr, T val) noexcept {
    return __atomic_fetch_or(reinterpret_cast<T*>(addr), val, __ATOMIC_SEQ_CST);
}

template <typename T>
[[gnu::always_inline]] inline T atomic_fetch_xor(uint64_t addr, T val) noexcept {
    return __atomic_fetch_xor(reinterpret_cast<T*>(addr), val, __ATOMIC_SEQ_CST);
}

template <typename T>
[[gnu::always_inline]] inline bool atomic_cmpxchg(uint64_t addr, T& expected, T desired) noexcept {
    return __atomic_compare_exchange_n(
        reinterpret_cast<T*>(addr), &expected, desired, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
}

[[gnu::always_inline]] inline bool atomic_cmpxchg16b(uint64_t addr, unsigned __int128& expected,
                                                    unsigned __int128 desired) noexcept {
#if SVM_ARCH_X86_64 && !defined(SVM_FORCE_PORTABLE_RUNTIME)
    uint64_t exp_lo = static_cast<uint64_t>(expected);
    uint64_t exp_hi = static_cast<uint64_t>(expected >> 64);
    const uint64_t des_lo = static_cast<uint64_t>(desired);
    const uint64_t des_hi = static_cast<uint64_t>(desired >> 64);
    bool ok = false;
    __asm__ volatile("lock cmpxchg16b %[mem]"
                     : "=@ccz"(ok), "+a"(exp_lo), "+d"(exp_hi), [mem] "+m"(*reinterpret_cast<volatile unsigned __int128*>(addr))
                     : "b"(des_lo), "c"(des_hi)
                     : "cc", "memory");
    expected = (static_cast<unsigned __int128>(exp_hi) << 64) | exp_lo;
    return ok;
#else
    return __atomic_compare_exchange_n(
        reinterpret_cast<unsigned __int128*>(addr), &expected, desired, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
#endif
}

template <typename T>
[[gnu::always_inline]] inline T fs_rd(int64_t off) noexcept {
    return rd<T>(static_cast<uint64_t>(static_cast<int64_t>(fs_base()) + off));
}

template <typename T>
[[gnu::always_inline]] inline void fs_wr(int64_t off, T val) noexcept {
    wr<T>(static_cast<uint64_t>(static_cast<int64_t>(fs_base()) + off), val);
}

template <typename To, typename From>
[[gnu::always_inline]] inline To bit_cast(const From& src) noexcept {
    static_assert(sizeof(To) == sizeof(From));
    To dst{};
    std::memcpy(&dst, &src, sizeof(To));
    return dst;
}

[[gnu::always_inline]] inline uint64_t rol64(uint64_t x, unsigned s) noexcept {
    s &= 63u;
    return s ? ((x << s) | (x >> (64u - s))) : x;
}

[[gnu::always_inline]] inline uint64_t ror64(uint64_t x, unsigned s) noexcept {
    s &= 63u;
    return s ? ((x >> s) | (x << (64u - s))) : x;
}

[[gnu::always_inline]] inline uint32_t rol32(uint32_t x, unsigned s) noexcept {
    s &= 31u;
    return s ? ((x << s) | (x >> (32u - s))) : x;
}

[[gnu::always_inline]] inline uint32_t ror32(uint32_t x, unsigned s) noexcept {
    s &= 31u;
    return s ? ((x >> s) | (x << (32u - s))) : x;
}

[[gnu::always_inline]] inline uint16_t rol16(uint16_t x, unsigned s) noexcept {
    s &= 15u;
    return s ? static_cast<uint16_t>((x << s) | (x >> (16u - s))) : x;
}

[[gnu::always_inline]] inline uint16_t ror16(uint16_t x, unsigned s) noexcept {
    s &= 15u;
    return s ? static_cast<uint16_t>((x >> s) | (x << (16u - s))) : x;
}

[[gnu::always_inline]] inline uint8_t rol8(uint8_t x, unsigned s) noexcept {
    s &= 7u;
    return s ? static_cast<uint8_t>((x << s) | (x >> (8u - s))) : x;
}

[[gnu::always_inline]] inline uint8_t ror8(uint8_t x, unsigned s) noexcept {
    s &= 7u;
    return s ? static_cast<uint8_t>((x >> s) | (x << (8u - s))) : x;
}

[[gnu::always_inline]] inline uint64_t shld64(uint64_t dst, uint64_t src, unsigned c) noexcept {
    c &= 63u;
    if (c == 0) return dst;
    return (dst << c) | (src >> (64u - c));
}

[[gnu::always_inline]] inline uint64_t shrd64(uint64_t dst, uint64_t src, unsigned c) noexcept {
    c &= 63u;
    if (c == 0) return dst;
    return (dst >> c) | (src << (64u - c));
}

[[gnu::always_inline]] inline uint32_t shld32(uint32_t dst, uint32_t src, unsigned c) noexcept {
    c &= 31u;
    if (c == 0) return dst;
    return (dst << c) | (src >> (32u - c));
}

[[gnu::always_inline]] inline uint32_t shrd32(uint32_t dst, uint32_t src, unsigned c) noexcept {
    c &= 31u;
    if (c == 0) return dst;
    return (dst >> c) | (src << (32u - c));
}

[[gnu::always_inline]] inline uint16_t bswap16(uint16_t x) noexcept { return __builtin_bswap16(x); }
[[gnu::always_inline]] inline uint32_t bswap32(uint32_t x) noexcept { return __builtin_bswap32(x); }
[[gnu::always_inline]] inline uint64_t bswap64(uint64_t x) noexcept { return __builtin_bswap64(x); }

[[gnu::always_inline]] inline uint64_t rdtsc() noexcept {
#if SVM_ARCH_X86_64 && !defined(SVM_FORCE_PORTABLE_RUNTIME)
    uint32_t lo = 0, hi = 0;
    asm volatile("rdtsc" : "=a"(lo), "=d"(hi));
    return (static_cast<uint64_t>(hi) << 32) | lo;
#elif SVM_ARCH_ARM64
    uint64_t v = 0;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(v));
    return v;
#else
    return static_cast<uint64_t>(__builtin_readcyclecounter());
#endif
}

[[gnu::always_inline]] inline uint64_t rdtscp(uint32_t& aux) noexcept {
#if SVM_ARCH_X86_64 && !defined(SVM_FORCE_PORTABLE_RUNTIME)
    uint32_t lo = 0, hi = 0, c = 0;
    asm volatile("rdtscp" : "=a"(lo), "=d"(hi), "=c"(c));
    aux = c;
    return (static_cast<uint64_t>(hi) << 32) | lo;
#else
    aux = 0u;
    return rdtsc();
#endif
}

// BMI1 exact semantics
[[gnu::always_inline]] inline uint32_t bextr32(uint32_t src, uint32_t ctrl) noexcept {
    unsigned start = ctrl & 0xFFu;
    unsigned len = (ctrl >> 8) & 0xFFu;
    if (start >= 32u || len == 0u) return 0u;
    uint32_t v = src >> start;
    if (len >= 32u) return v;
    return v & ((1u << len) - 1u);
}

[[gnu::always_inline]] inline uint64_t bextr64(uint64_t src, uint64_t ctrl) noexcept {
    unsigned start = static_cast<unsigned>(ctrl & 0xFFu);
    unsigned len = static_cast<unsigned>((ctrl >> 8) & 0xFFu);
    if (start >= 64u || len == 0u) return 0ULL;
    uint64_t v = src >> start;
    if (len >= 64u) return v;
    return v & ((1ULL << len) - 1ULL);
}

[[gnu::always_inline]] inline uint32_t blsi32(uint32_t x) noexcept { return x & (0u - x); }
[[gnu::always_inline]] inline uint64_t blsi64(uint64_t x) noexcept { return x & (0ULL - x); }
[[gnu::always_inline]] inline uint32_t blsr32(uint32_t x) noexcept { return x & (x - 1u); }
[[gnu::always_inline]] inline uint64_t blsr64(uint64_t x) noexcept { return x & (x - 1ULL); }
[[gnu::always_inline]] inline uint32_t blsmsk32(uint32_t x) noexcept { return x ^ (x - 1u); }
[[gnu::always_inline]] inline uint64_t blsmsk64(uint64_t x) noexcept { return x ^ (x - 1ULL); }

struct Div64 { uint64_t quo; uint64_t rem; };
struct Div32 { uint32_t quo; uint32_t rem; };
struct Div16 { uint16_t quo; uint16_t rem; };

[[gnu::always_inline]] inline Div64 udiv128(uint64_t hi, uint64_t lo, uint64_t d) noexcept {
#if SVM_ARCH_X86_64 && !defined(SVM_FORCE_PORTABLE_RUNTIME)
    uint64_t q, r;
    __asm__("divq %[div]" : "=a"(q), "=d"(r) : "d"(hi), "a"(lo), [div] "rm"(d));
    return {q, r};
#else
    if (d == 0ULL) return {0ULL, 0ULL};
    uint64_t r = hi;
    uint64_t q = lo;
    for (int i = 0; i < 64; ++i) {
        const uint64_t msb = r >> 63;
        r = (r << 1) | (q >> 63);
        q <<= 1;
        if (msb != 0ULL || r >= d) {
            r -= d;
            q |= 1ULL;
        }
    }
    return {q, r};
#endif
}

[[gnu::always_inline]] inline Div64 sdiv128(int64_t hi, uint64_t lo, int64_t d) noexcept {
#if SVM_ARCH_X86_64 && !defined(SVM_FORCE_PORTABLE_RUNTIME)
    uint64_t q, r;
    __asm__("idivq %[div]" : "=a"(q), "=d"(r) : "d"(hi), "a"(lo), [div] "rm"(d));
    return {q, r};
#else
    if (d == 0) return {0ULL, 0ULL};
    const bool num_neg = (hi < 0);
    const bool den_neg = (d < 0);
    uint64_t mag_lo = lo;
    uint64_t mag_hi = static_cast<uint64_t>(hi);
    if (num_neg) {
        mag_lo = 0ULL - lo;
        mag_hi = static_cast<uint64_t>(~hi) + (mag_lo == 0ULL ? 1ULL : 0ULL);
    }
    const uint64_t d_abs = den_neg ? (0ULL - static_cast<uint64_t>(d)) : static_cast<uint64_t>(d);
    const Div64 u = udiv128(mag_hi, mag_lo, d_abs);
    const uint64_t q = (num_neg != den_neg) ? (0ULL - u.quo) : u.quo;
    const uint64_t r = num_neg ? (0ULL - u.rem) : u.rem;
    return {q, r};
#endif
}

[[gnu::always_inline]] inline Div32 udiv64(uint32_t hi, uint32_t lo, uint32_t d) noexcept {
    uint64_t n = (static_cast<uint64_t>(hi) << 32) | lo;
    return {static_cast<uint32_t>(n / d), static_cast<uint32_t>(n % d)};
}

[[gnu::always_inline]] inline Div32 sdiv64(int32_t hi, uint32_t lo, int32_t d) noexcept {
    int64_t n = (static_cast<int64_t>(hi) << 32) | lo;
    return {static_cast<uint32_t>(static_cast<int32_t>(n / d)),
            static_cast<uint32_t>(static_cast<int32_t>(n % d))};
}

[[gnu::always_inline]] inline Div16 udiv32(uint16_t hi, uint16_t lo, uint16_t d) noexcept {
    uint32_t n = (static_cast<uint32_t>(hi) << 16) | lo;
    return {static_cast<uint16_t>(n / d), static_cast<uint16_t>(n % d)};
}

[[gnu::always_inline]] inline Div16 sdiv32(int16_t hi, uint16_t lo, int16_t d) noexcept {
    int32_t n = (static_cast<int32_t>(hi) << 16) | lo;
    return {static_cast<uint16_t>(static_cast<int16_t>(n / d)),
            static_cast<uint16_t>(static_cast<int16_t>(n % d))};
}

[[gnu::always_inline]] inline uint16_t udiv8(uint16_t ax, uint8_t d) noexcept {
    if (d == 0u) return ax;
    const uint16_t quo = static_cast<uint16_t>(ax / d) & 0xFFu;
    const uint16_t rem = static_cast<uint16_t>(ax % d) & 0xFFu;
    return static_cast<uint16_t>((rem << 8) | quo);
}

[[gnu::always_inline]] inline uint16_t sdiv8(int16_t ax, int8_t d) noexcept {
    if (d == 0) return static_cast<uint16_t>(ax);
    const uint16_t quo = static_cast<uint16_t>(static_cast<uint8_t>(static_cast<int8_t>(ax / d)));
    const uint16_t rem = static_cast<uint16_t>(static_cast<uint8_t>(static_cast<int8_t>(ax % d)));
    return static_cast<uint16_t>((rem << 8) | quo);
}

struct Mul128 { uint64_t lo; uint64_t hi; };

[[gnu::always_inline]] inline Mul128 umul64(uint64_t a, uint64_t b) noexcept {
    unsigned __int128 r = static_cast<unsigned __int128>(a) * b;
    return {static_cast<uint64_t>(r), static_cast<uint64_t>(r >> 64)};
}

[[gnu::always_inline]] inline Mul128 imul64(int64_t a, int64_t b) noexcept {
    __int128 r = static_cast<__int128>(a) * b;
    return {static_cast<uint64_t>(r), static_cast<uint64_t>(r >> 64)};
}

// 128-bit XMM lane container
struct alignas(16) Xmm {
    uint64_t lo = 0;
    uint64_t hi = 0;

    [[gnu::always_inline]] float f32(int i = 0) const noexcept {
        uint32_t u = (i < 2) ? static_cast<uint32_t>(lo >> (i * 32))
                             : static_cast<uint32_t>(hi >> ((i - 2) * 32));
        return bit_cast<float>(u);
    }
    [[gnu::always_inline]] double f64(int i = 0) const noexcept {
        return bit_cast<double>(i == 0 ? lo : hi);
    }
    [[gnu::always_inline]] __m128 ps() const noexcept {
        __m128 r;
        std::memcpy(&r, this, 16);
        return r;
    }
    [[gnu::always_inline]] __m128d pd() const noexcept {
        __m128d r;
        std::memcpy(&r, this, 16);
        return r;
    }
    [[gnu::always_inline]] __m128i si() const noexcept {
        __m128i r;
        std::memcpy(&r, this, 16);
        return r;
    }
    [[gnu::always_inline]] static Xmm from_ps(__m128 v) noexcept {
        Xmm r;
        std::memcpy(&r, &v, 16);
        return r;
    }
    [[gnu::always_inline]] static Xmm from_pd(__m128d v) noexcept {
        Xmm r;
        std::memcpy(&r, &v, 16);
        return r;
    }
    [[gnu::always_inline]] static Xmm from_si(__m128i v) noexcept {
        Xmm r;
        std::memcpy(&r, &v, 16);
        return r;
    }
    [[gnu::always_inline]] static Xmm from_f32(float v) noexcept {
        Xmm r;
        uint32_t u = bit_cast<uint32_t>(v);
        r.lo = u;
        r.hi = 0;
        return r;
    }
    [[gnu::always_inline]] static Xmm from_f64(double v) noexcept {
        Xmm r;
        r.lo = bit_cast<uint64_t>(v);
        r.hi = 0;
        return r;
    }
};
static_assert(sizeof(Xmm) == 16);

// 256-bit YMM lane container for AVX1
struct alignas(32) Ymm {
    Xmm lo{};
    Xmm hi{};

    [[gnu::always_inline]] __m256 ps256() const noexcept {
        __m256 r;
        std::memcpy(&r, this, 32);
        return r;
    }
    [[gnu::always_inline]] __m256d pd256() const noexcept {
        __m256d r;
        std::memcpy(&r, this, 32);
        return r;
    }
    [[gnu::always_inline]] __m256i si256() const noexcept {
        __m256i r;
        std::memcpy(&r, this, 32);
        return r;
    }
    [[gnu::always_inline]] static Ymm from_ps256(__m256 v) noexcept {
        Ymm r;
        std::memcpy(&r, &v, 32);
        return r;
    }
    [[gnu::always_inline]] static Ymm from_pd256(__m256d v) noexcept {
        Ymm r;
        std::memcpy(&r, &v, 32);
        return r;
    }
    [[gnu::always_inline]] static Ymm from_si256(__m256i v) noexcept {
        Ymm r;
        std::memcpy(&r, &v, 32);
        return r;
    }
};
static_assert(sizeof(Ymm) == 32);

} // namespace svm

// ---- C++ exceptions (sysvmatch.eh_tables). A call that the guest's exception table covers is lifted as
//   SVM_EH_TRY { call } SVM_EH_CATCH { static constexpr svm::eh::Action _eh[] = {...};
//                                      if (SVM_EH_LAND(_eh)) goto landing_pad; SVM_EH_RETHROW; }
// With -fexceptions a guest exception (thrown by the runtime's __cxa_throw, svm_eh.hpp) enters the landing pad
// with rax and rdx as the guest expects. Without it the landing pads are unreachable and nothing is referenced.
namespace svm {
struct GuestException {
    void* hdr;
};
namespace eh {
struct Action {
    int32_t filter;  // > 0 catch clause, 0 cleanup, < 0 exception specification (never matched)
    uint32_t kind;   // 0 catch-all, 1 typeinfo at guest RVA ref, 2 pointer to typeinfo stored at guest RVA ref
    uint64_t ref;
};
bool land(const GuestException& gx, const Action* acts, unsigned n, uint64_t& rax, uint64_t& rdx);
}  // namespace eh
}  // namespace svm
#if defined(__cpp_exceptions) || defined(__EXCEPTIONS)
#  define SVM_EH_TRY try
#  define SVM_EH_CATCH catch (::svm::GuestException & svm_gx_)
#  define SVM_EH_LAND(A) ::svm::eh::land(svm_gx_, A, sizeof(A) / sizeof((A)[0]), rax, rdx)
#  define SVM_EH_RETHROW throw
#else
#  define SVM_EH_TRY
#  define SVM_EH_CATCH if (false)
#  define SVM_EH_LAND(A) ((void)(A), false)
#  define SVM_EH_RETHROW ((void)0)
#endif
