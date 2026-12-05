#ifndef X64MATCH_V7_COMMON_HPP
#define X64MATCH_V7_COMMON_HPP
// Self-contained Win64-MSVC C++20 runtime helpers for Phase 5 v7 (always_X64MATCH_V7_ALWAYS_INLINE + zero COFF helper outlining).
// Freestanding-safe (-Wall -Wextra -Wpedantic -Werror), zero X64MATCH_V7_ALWAYS_INLINE asm.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

extern "C" uint8_t __x64m_rva_00000000[];

#if defined(__clang__) || defined(__GNUC__)
#define X64MATCH_V7_ALWAYS_INLINE __attribute__((always_inline)) inline
#else
#define X64MATCH_V7_ALWAYS_INLINE inline
#endif

// Win64-MSVC C++20 table-driven & scalar memory helpers for Phase 5 straight-line initializers & registrars.
// Uses __x64m_rva_00000000 for 100% position-independent PE image-base relocation in x64match sandbox / COFF.



namespace x64match::phase5 {

struct PtrInitEntry {
    uint32_t dst_rva;
    uint32_t target_rva;
};

struct U64InitEntry {
    uint32_t dst_rva;
    uint64_t val;
};

struct U32InitEntry {
    uint32_t dst_rva;
    uint32_t val;
};

struct U16InitEntry {
    uint32_t dst_rva;
    uint16_t val;
};

struct U8InitEntry {
    uint32_t dst_rva;
    uint8_t val;
};

struct ZeroRunEntry {
    uint32_t dst_rva;
    uint32_t len;
};

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE uint64_t rva_va(uint32_t rva) noexcept {
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(__x64m_rva_00000000 + rva));
}

template <typename T>
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE T read_mem(uint64_t addr) noexcept {
    T v{};
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<uintptr_t>(addr)), sizeof(T));
    return v;
}

template <typename T>
X64MATCH_V7_ALWAYS_INLINE void write_mem(uint64_t addr, T val) noexcept {
    std::memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(addr)), &val, sizeof(T));
}

template <typename T>
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE T read_rva(uint32_t rva) noexcept {
    T v{};
    std::memcpy(&v, __x64m_rva_00000000 + rva, sizeof(T));
    return v;
}

template <typename T>
X64MATCH_V7_ALWAYS_INLINE void write_rva(uint32_t rva, T val) noexcept {
    std::memcpy(__x64m_rva_00000000 + rva, &val, sizeof(T));
}

X64MATCH_V7_ALWAYS_INLINE void write_rva_ptr(uint32_t dst_rva, uint32_t target_rva) noexcept {
    const uint64_t v = rva_va(target_rva);
    std::memcpy(__x64m_rva_00000000 + dst_rva, &v, sizeof(v));
}

X64MATCH_V7_ALWAYS_INLINE void apply_ptrs(const PtrInitEntry* entries, size_t count) noexcept {
    uint8_t* const base = __x64m_rva_00000000;
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(base);
    for (size_t i = 0; i < count; ++i) {
        const uint64_t v = static_cast<uint64_t>(base_addr + entries[i].target_rva);
        std::memcpy(base + entries[i].dst_rva, &v, sizeof(v));
    }
}

X64MATCH_V7_ALWAYS_INLINE void apply_u64s(const U64InitEntry* entries, size_t count) noexcept {
    uint8_t* const base = __x64m_rva_00000000;
    for (size_t i = 0; i < count; ++i) {
        std::memcpy(base + entries[i].dst_rva, &entries[i].val, sizeof(uint64_t));
    }
}

X64MATCH_V7_ALWAYS_INLINE void apply_u32s(const U32InitEntry* entries, size_t count) noexcept {
    uint8_t* const base = __x64m_rva_00000000;
    for (size_t i = 0; i < count; ++i) {
        std::memcpy(base + entries[i].dst_rva, &entries[i].val, sizeof(uint32_t));
    }
}

X64MATCH_V7_ALWAYS_INLINE void apply_u16s(const U16InitEntry* entries, size_t count) noexcept {
    uint8_t* const base = __x64m_rva_00000000;
    for (size_t i = 0; i < count; ++i) {
        std::memcpy(base + entries[i].dst_rva, &entries[i].val, sizeof(uint16_t));
    }
}

X64MATCH_V7_ALWAYS_INLINE void apply_u8s(const U8InitEntry* entries, size_t count) noexcept {
    uint8_t* const base = __x64m_rva_00000000;
    for (size_t i = 0; i < count; ++i) {
        base[entries[i].dst_rva] = entries[i].val;
    }
}

X64MATCH_V7_ALWAYS_INLINE void apply_zeros(const ZeroRunEntry* entries, size_t count) noexcept {
    uint8_t* const base = __x64m_rva_00000000;
    for (size_t i = 0; i < count; ++i) {
        std::memset(base + entries[i].dst_rva, 0, entries[i].len);
    }
}

}  // namespace x64match::phase5

// Win64-MSVC C++20 runtime helpers for Phase 5B Acyclic-DAG deterministic lifting.
// Freestanding-safe (-Wall -Wextra -Wpedantic -Werror), zero local includes, zero X64MATCH_V7_ALWAYS_INLINE asm.


namespace x64match::phase5_dag {

using x64match::phase5::read_mem;
using x64match::phase5::read_rva;
using x64match::phase5::rva_va;
using x64match::phase5::write_mem;
using x64match::phase5::write_rva;
using x64match::phase5::write_rva_ptr;

__extension__ using u128_t = unsigned __int128;
__extension__ using i128_t = __int128;

struct Flags {
    uint8_t cf = 0;
    uint8_t zf = 0;
    uint8_t sf = 0;
    uint8_t of = 0;
    uint8_t pf = 0;
};

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE uint8_t parity8(uint8_t v) noexcept {
    v ^= static_cast<uint8_t>(v >> 4);
    v ^= static_cast<uint8_t>(v >> 2);
    v ^= static_cast<uint8_t>(v >> 1);
    return static_cast<uint8_t>((v & 1U) ^ 1U);
}

template <typename T>
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE Flags logic_flags(T res) noexcept {
    constexpr unsigned bits = sizeof(T) * 8U;
    return Flags{
        0,
        static_cast<uint8_t>(res == 0),
        static_cast<uint8_t>((res >> (bits - 1U)) & 1U),
        0,
        parity8(static_cast<uint8_t>(res & 0xFFU)),
    };
}

template <typename T>
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE Flags cmp_flags(T lhs, T rhs) noexcept {
    constexpr unsigned bits = sizeof(T) * 8U;
    const T res = static_cast<T>(lhs - rhs);
    const T msb_mask = static_cast<T>(T(1) << (bits - 1U));
    const uint8_t cf = static_cast<uint8_t>(lhs < rhs);
    const uint8_t zf = static_cast<uint8_t>(res == 0);
    const uint8_t sf = static_cast<uint8_t>((res & msb_mask) != 0);
    const uint8_t of = static_cast<uint8_t>((((lhs ^ rhs) & (lhs ^ res)) & msb_mask) != 0);
    return Flags{cf, zf, sf, of, parity8(static_cast<uint8_t>(res & 0xFFU))};
}

template <typename T>
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE Flags add_flags(T lhs, T rhs, T& out) noexcept {
    constexpr unsigned bits = sizeof(T) * 8U;
    const T res = static_cast<T>(lhs + rhs);
    out = res;
    const T msb_mask = static_cast<T>(T(1) << (bits - 1U));
    const uint8_t cf = static_cast<uint8_t>(res < lhs);
    const uint8_t zf = static_cast<uint8_t>(res == 0);
    const uint8_t sf = static_cast<uint8_t>((res & msb_mask) != 0);
    const uint8_t of = static_cast<uint8_t>((((~(lhs ^ rhs)) & (lhs ^ res)) & msb_mask) != 0);
    return Flags{cf, zf, sf, of, parity8(static_cast<uint8_t>(res & 0xFFU))};
}

template <typename T>
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE Flags sub_flags(T lhs, T rhs, T& out) noexcept {
    out = static_cast<T>(lhs - rhs);
    return cmp_flags<T>(lhs, rhs);
}

template <typename T>
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE Flags adc_flags(T lhs, T rhs, uint8_t cf_in, T& out) noexcept {
    constexpr unsigned bits = sizeof(T) * 8U;
    const uint8_t c_bit = static_cast<uint8_t>(cf_in & 1U);
    const T sum1 = static_cast<T>(lhs + rhs);
    const uint8_t c1 = static_cast<uint8_t>(sum1 < lhs);
    const T res = static_cast<T>(sum1 + static_cast<T>(c_bit));
    const uint8_t c2 = static_cast<uint8_t>(res < sum1);
    out = res;
    const T msb_mask = static_cast<T>(T(1) << (bits - 1U));
    const uint8_t of1 = static_cast<uint8_t>((((~(lhs ^ rhs)) & (lhs ^ sum1)) & msb_mask) != 0);
    const uint8_t of2 = static_cast<uint8_t>((c_bit != 0) && (sum1 == static_cast<T>(msb_mask - T(1))));
    return Flags{
        static_cast<uint8_t>(c1 | c2),
        static_cast<uint8_t>(res == 0),
        static_cast<uint8_t>((res & msb_mask) != 0),
        static_cast<uint8_t>(of1 ^ of2),
        parity8(static_cast<uint8_t>(res & 0xFFU)),
    };
}

template <typename T>
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE Flags sbb_flags(T lhs, T rhs, uint8_t cf_in, T& out) noexcept {
    constexpr unsigned bits = sizeof(T) * 8U;
    const uint8_t b_bit = static_cast<uint8_t>(cf_in & 1U);
    const T sub1 = static_cast<T>(lhs - rhs);
    const uint8_t b1 = static_cast<uint8_t>(lhs < rhs);
    const T res = static_cast<T>(sub1 - static_cast<T>(b_bit));
    const uint8_t b2 = static_cast<uint8_t>(sub1 < static_cast<T>(b_bit));
    out = res;
    const T msb_mask = static_cast<T>(T(1) << (bits - 1U));
    const uint8_t of1 = static_cast<uint8_t>((((lhs ^ rhs) & (lhs ^ sub1)) & msb_mask) != 0);
    const uint8_t of2 = static_cast<uint8_t>((b_bit != 0) && (sub1 == msb_mask));
    return Flags{
        static_cast<uint8_t>(b1 | b2),
        static_cast<uint8_t>(res == 0),
        static_cast<uint8_t>((res & msb_mask) != 0),
        static_cast<uint8_t>(of1 ^ of2),
        parity8(static_cast<uint8_t>(res & 0xFFU)),
    };
}

template <typename T>
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE Flags inc_flags(T val, Flags prev, T& out) noexcept {
    T dummy{};
    Flags f = add_flags<T>(val, T(1), dummy);
    out = dummy;
    f.cf = prev.cf;
    return f;
}

template <typename T>
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE Flags dec_flags(T val, Flags prev, T& out) noexcept {
    Flags f = sub_flags<T>(val, T(1), out);
    f.cf = prev.cf;
    return f;
}

template <typename T>
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE Flags neg_flags(T val, T& out) noexcept {
    constexpr unsigned bits = sizeof(T) * 8U;
    const T msb_mask = static_cast<T>(T(1) << (bits - 1U));
    const T res = static_cast<T>(T(0) - val);
    out = res;
    return Flags{
        static_cast<uint8_t>(val != 0),
        static_cast<uint8_t>(res == 0),
        static_cast<uint8_t>((res & msb_mask) != 0),
        static_cast<uint8_t>(val == msb_mask),
        parity8(static_cast<uint8_t>(res & 0xFFU)),
    };
}

template <typename T>
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE T sar_x(T val, unsigned cnt) noexcept {
    constexpr unsigned mask = (sizeof(T) == 8) ? 63U : 31U;
    const unsigned sh = cnt & mask;
    if constexpr (sizeof(T) == 1) {
        return static_cast<T>(static_cast<int8_t>(val) >> sh);
    } else if constexpr (sizeof(T) == 2) {
        return static_cast<T>(static_cast<int16_t>(val) >> sh);
    } else if constexpr (sizeof(T) == 4) {
        return static_cast<T>(static_cast<int32_t>(val) >> sh);
    } else {
        return static_cast<T>(static_cast<int64_t>(val) >> sh);
    }
}

template <typename T>
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE T rotl_x(T val, unsigned cnt) noexcept {
    constexpr unsigned bits = sizeof(T) * 8U;
    const unsigned sh = cnt & ((bits == 64U) ? 63U : 31U);
    const unsigned r = sh % bits;
    if (r == 0U) return val;
    return static_cast<T>((val << r) | (val >> (bits - r)));
}

template <typename T>
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE T rotr_x(T val, unsigned cnt) noexcept {
    constexpr unsigned bits = sizeof(T) * 8U;
    const unsigned sh = cnt & ((bits == 64U) ? 63U : 31U);
    const unsigned r = sh % bits;
    if (r == 0U) return val;
    return static_cast<T>((val >> r) | (val << (bits - r)));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE Flags bt_flags(uint64_t val, uint64_t bit_idx, Flags prev, unsigned width_bits) noexcept {
    prev.cf = static_cast<uint8_t>((val >> (bit_idx & (width_bits - 1U))) & 1ULL);
    return prev;
}

template <typename T>
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE Flags shl_flags(T val, unsigned cnt, Flags prev, T& out) noexcept {
    constexpr unsigned bits = sizeof(T) * 8U;
    constexpr unsigned mask = (bits == 64U) ? 63U : 31U;
    const unsigned sh = cnt & mask;
    if (sh == 0U) {
        out = val;
        return prev;
    }
    const uint64_t uv = static_cast<uint64_t>(val);
    const uint8_t cf = (sh <= bits) ? static_cast<uint8_t>((uv >> (bits - sh)) & 1ULL) : 0U;
    const T res = (sh < bits) ? static_cast<T>(uv << sh) : T(0);
    out = res;
    const T msb_mask = static_cast<T>(T(1) << (bits - 1U));
    const uint8_t sf = static_cast<uint8_t>((res & msb_mask) != 0);
    const uint8_t of = (sh == 1U) ? static_cast<uint8_t>(sf ^ cf) : prev.of;
    return Flags{cf, static_cast<uint8_t>(res == 0), sf, of, parity8(static_cast<uint8_t>(res & 0xFFU))};
}

template <typename T>
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE Flags shr_flags(T val, unsigned cnt, Flags prev, T& out) noexcept {
    constexpr unsigned bits = sizeof(T) * 8U;
    constexpr unsigned mask = (bits == 64U) ? 63U : 31U;
    const unsigned sh = cnt & mask;
    if (sh == 0U) {
        out = val;
        return prev;
    }
    const uint64_t uv = static_cast<uint64_t>(val);
    const uint8_t cf = (sh <= bits) ? static_cast<uint8_t>((uv >> (sh - 1U)) & 1ULL) : 0U;
    const T res = (sh < bits) ? static_cast<T>(uv >> sh) : T(0);
    out = res;
    const T msb_mask = static_cast<T>(T(1) << (bits - 1U));
    const uint8_t sf = static_cast<uint8_t>((res & msb_mask) != 0);
    const uint8_t of = (sh == 1U) ? static_cast<uint8_t>((val & msb_mask) != 0) : prev.of;
    return Flags{cf, static_cast<uint8_t>(res == 0), sf, of, parity8(static_cast<uint8_t>(res & 0xFFU))};
}

template <typename T>
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE Flags sar_flags(T val, unsigned cnt, Flags prev, T& out) noexcept {
    constexpr unsigned bits = sizeof(T) * 8U;
    constexpr unsigned mask = (bits == 64U) ? 63U : 31U;
    const unsigned sh = cnt & mask;
    if (sh == 0U) {
        out = val;
        return prev;
    }
    const T prev_step = sar_x<T>(val, sh - 1U);
    const uint8_t cf = static_cast<uint8_t>(prev_step & 1U);
    const T res = sar_x<T>(val, sh);
    out = res;
    const T msb_mask = static_cast<T>(T(1) << (bits - 1U));
    const uint8_t sf = static_cast<uint8_t>((res & msb_mask) != 0);
    const uint8_t of = (sh == 1U) ? 0U : prev.of;
    return Flags{cf, static_cast<uint8_t>(res == 0), sf, of, parity8(static_cast<uint8_t>(res & 0xFFU))};
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE Flags ucomiss_flags(__m128i a, __m128i b) noexcept {
    const float fa = _mm_cvtss_f32(_mm_castsi128_ps(a));
    const float fb = _mm_cvtss_f32(_mm_castsi128_ps(b));
    if (!(fa <= fb) && !(fa > fb)) {
        return Flags{1, 1, 0, 0, 1};
    }
    if (fa < fb) {
        return Flags{1, 0, 0, 0, 0};
    }
    if (fa > fb) {
        return Flags{0, 0, 0, 0, 0};
    }
    return Flags{0, 1, 0, 0, 0};
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE Flags ucomisd_flags(__m128i a, __m128i b) noexcept {
    const double da = _mm_cvtsd_f64(_mm_castsi128_pd(a));
    const double db = _mm_cvtsd_f64(_mm_castsi128_pd(b));
    if (!(da <= db) && !(da > db)) {
        return Flags{1, 1, 0, 0, 1};
    }
    if (da < db) {
        return Flags{1, 0, 0, 0, 0};
    }
    if (da > db) {
        return Flags{0, 0, 0, 0, 0};
    }
    return Flags{0, 1, 0, 0, 0};
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE bool cc_o(Flags f) noexcept { return f.of != 0; }
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE bool cc_no(Flags f) noexcept { return f.of == 0; }
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE bool cc_b(Flags f) noexcept { return f.cf != 0; }
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE bool cc_ae(Flags f) noexcept { return f.cf == 0; }
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE bool cc_e(Flags f) noexcept { return f.zf != 0; }
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE bool cc_ne(Flags f) noexcept { return f.zf == 0; }
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE bool cc_be(Flags f) noexcept { return (f.cf | f.zf) != 0; }
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE bool cc_a(Flags f) noexcept { return f.cf == 0 && f.zf == 0; }
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE bool cc_s(Flags f) noexcept { return f.sf != 0; }
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE bool cc_ns(Flags f) noexcept { return f.sf == 0; }
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE bool cc_p(Flags f) noexcept { return f.pf != 0; }
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE bool cc_np(Flags f) noexcept { return f.pf == 0; }
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE bool cc_l(Flags f) noexcept { return f.sf != f.of; }
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE bool cc_ge(Flags f) noexcept { return f.sf == f.of; }
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE bool cc_le(Flags f) noexcept { return f.zf != 0 || f.sf != f.of; }
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE bool cc_g(Flags f) noexcept { return f.zf == 0 && f.sf == f.of; }

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE uint64_t mul64_step(uint64_t a, uint64_t b, uint64_t& hi_out) noexcept {
    const u128_t prod = static_cast<u128_t>(a) * static_cast<u128_t>(b);
    hi_out = static_cast<uint64_t>(prod >> 64);
    return static_cast<uint64_t>(prod);
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE uint64_t imul64_step(int64_t a, int64_t b, uint64_t& hi_out) noexcept {
    const i128_t prod = static_cast<i128_t>(a) * static_cast<i128_t>(b);
    hi_out = static_cast<uint64_t>(static_cast<u128_t>(prod) >> 64);
    return static_cast<uint64_t>(prod);
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE uint64_t div64_step(uint64_t lo, uint64_t hi, uint64_t divisor, uint64_t& rem_out) noexcept {
    const u128_t num = (static_cast<u128_t>(hi) << 64) | static_cast<u128_t>(lo);
    rem_out = static_cast<uint64_t>(num % static_cast<u128_t>(divisor));
    return static_cast<uint64_t>(num / static_cast<u128_t>(divisor));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE uint64_t idiv64_step(uint64_t lo, uint64_t hi, int64_t divisor, uint64_t& rem_out) noexcept {
    const i128_t num = static_cast<i128_t>((static_cast<u128_t>(hi) << 64) | static_cast<u128_t>(lo));
    rem_out = static_cast<uint64_t>(static_cast<int64_t>(num % static_cast<i128_t>(divisor)));
    return static_cast<uint64_t>(static_cast<int64_t>(num / static_cast<i128_t>(divisor)));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE uint64_t write_lo32(uint64_t val) noexcept {
    return static_cast<uint64_t>(static_cast<uint32_t>(val));
}
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE uint64_t write_lo16(uint64_t reg, uint16_t val) noexcept {
    return (reg & ~0xFFFFULL) | static_cast<uint64_t>(val);
}
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE uint64_t write_lo8(uint64_t reg, uint8_t val) noexcept {
    return (reg & ~0xFFULL) | static_cast<uint64_t>(val);
}
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE uint64_t write_hi8(uint64_t reg, uint8_t val) noexcept {
    return (reg & ~0xFF00ULL) | (static_cast<uint64_t>(val) << 8);
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE uint8_t read_hi8(uint64_t reg) noexcept {
    return static_cast<uint8_t>((reg >> 8) & 0xFFU);
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE uint32_t bswap32(uint32_t v) noexcept {
    return ((v & 0xFFU) << 24) | ((v & 0xFF00U) << 8) | ((v & 0xFF0000U) >> 8) | ((v & 0xFF000000U) >> 24);
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE uint64_t bswap64(uint64_t v) noexcept {
    return (static_cast<uint64_t>(bswap32(static_cast<uint32_t>(v))) << 32) |
           static_cast<uint64_t>(bswap32(static_cast<uint32_t>(v >> 32)));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE uint64_t popcnt_x(uint64_t v, unsigned bits) noexcept {
    const uint64_t mask = (bits == 64U) ? ~0ULL : ((1ULL << bits) - 1ULL);
    return static_cast<uint64_t>(__builtin_popcountll(v & mask));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE uint64_t tzcnt_x(uint64_t v, unsigned bits) noexcept {
    const uint64_t mask = (bits == 64U) ? ~0ULL : ((1ULL << bits) - 1ULL);
    const uint64_t x = v & mask;
    return x == 0 ? static_cast<uint64_t>(bits) : static_cast<uint64_t>(__builtin_ctzll(x));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE uint64_t lzcnt_x(uint64_t v, unsigned bits) noexcept {
    const uint64_t mask = (bits == 64U) ? ~0ULL : ((1ULL << bits) - 1ULL);
    const uint64_t x = v & mask;
    if (x == 0) return static_cast<uint64_t>(bits);
    return static_cast<uint64_t>(__builtin_clzll(x) - (64U - bits));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE uint64_t bextr_x(uint64_t src, uint64_t ctrl, unsigned bits) noexcept {
    const uint64_t mask = (bits == 64U) ? ~0ULL : ((1ULL << bits) - 1ULL);
    const unsigned start = static_cast<unsigned>(ctrl & 0xFFU);
    const unsigned len = static_cast<unsigned>((ctrl >> 8) & 0xFFU);
    if (len == 0U || start >= bits) return 0ULL;
    const uint64_t shifted = (src & mask) >> start;
    if (len >= bits) return shifted;
    return shifted & ((1ULL << len) - 1ULL);
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m128i xmm_u64x2(uint64_t lo, uint64_t hi) noexcept {
    return _mm_set_epi64x(static_cast<long long>(hi), static_cast<long long>(lo));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m128i xmm_f32_scalar(float v) noexcept {
    return _mm_castps_si128(_mm_set_ss(v));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m128i xmm_f64_scalar(double v) noexcept {
    return _mm_castpd_si128(_mm_set_sd(v));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE float xmm_to_f32(__m128i x) noexcept {
    return _mm_cvtss_f32(_mm_castsi128_ps(x));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m128i xmm_load_ss(uint64_t addr) noexcept {
    float v = 0.0f;
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<uintptr_t>(addr)), 4);
    return _mm_castps_si128(_mm_set_ss(v));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m128i xmm_load_sd(uint64_t addr) noexcept {
    double v = 0.0;
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<uintptr_t>(addr)), 8);
    return _mm_castpd_si128(_mm_set_sd(v));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m128i xmm_load128(uint64_t addr) noexcept {
    __m128i v{};
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<uintptr_t>(addr)), 16);
    return v;
}

X64MATCH_V7_ALWAYS_INLINE void xmm_store32(uint64_t addr, __m128i x) noexcept {
    const uint32_t v = static_cast<uint32_t>(_mm_cvtsi128_si32(x));
    std::memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(addr)), &v, 4);
}

X64MATCH_V7_ALWAYS_INLINE void xmm_store64(uint64_t addr, __m128i x) noexcept {
    const uint64_t v = static_cast<uint64_t>(_mm_cvtsi128_si64(x));
    std::memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(addr)), &v, 8);
}

X64MATCH_V7_ALWAYS_INLINE void xmm_store128(uint64_t addr, __m128i x) noexcept {
    std::memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(addr)), &x, 16);
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE uint64_t xmm_lo64(__m128i x) noexcept {
    return static_cast<uint64_t>(_mm_cvtsi128_si64(x));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE uint64_t xmm_hi64(__m128i x) noexcept {
    return static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_srli_si128(x, 8)));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m128i xmm_set_lo64(__m128i dst, uint64_t v) noexcept {
    return _mm_castpd_si128(_mm_move_sd(_mm_castsi128_pd(dst), _mm_castsi128_pd(_mm_cvtsi64_si128(static_cast<long long>(v)))));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m128i xmm_set_hi64(__m128i dst, uint64_t v) noexcept {
    return _mm_castpd_si128(_mm_unpacklo_pd(_mm_castsi128_pd(dst), _mm_castsi128_pd(_mm_cvtsi64_si128(static_cast<long long>(v)))));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m128 as_ps(__m128i x) noexcept { return _mm_castsi128_ps(x); }
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m128i from_ps(__m128 x) noexcept { return _mm_castps_si128(x); }
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m128d as_pd(__m128i x) noexcept { return _mm_castsi128_pd(x); }
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m128i from_pd(__m128d x) noexcept { return _mm_castpd_si128(x); }

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m128i xmm_bcast_ss_mem(uint64_t addr) noexcept {
    float v = 0.0f;
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<uintptr_t>(addr)), 4);
    return _mm_castps_si128(_mm_set1_ps(v));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m128i xmm_bcast_sd_mem(uint64_t addr) noexcept {
    double v = 0.0;
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<uintptr_t>(addr)), 8);
    return _mm_castpd_si128(_mm_set1_pd(v));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m128i xmm_load32_zero(uint64_t addr) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<uintptr_t>(addr)), 4);
    return _mm_cvtsi32_si128(static_cast<int>(v));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m128i xmm_load64_zero(uint64_t addr) noexcept {
    uint64_t v = 0;
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<uintptr_t>(addr)), 8);
    return _mm_cvtsi64_si128(static_cast<long long>(v));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE uint16_t bswap16(uint16_t v) noexcept {
    return static_cast<uint16_t>((v >> 8) | (v << 8));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE uint64_t bzhi_x(uint64_t src, uint64_t idx, unsigned bits, Flags& fl) noexcept {
    const unsigned n = static_cast<unsigned>(idx & 0xFFU);
    const uint64_t width_mask = (bits == 64U) ? ~0ULL : ((1ULL << bits) - 1ULL);
    const uint64_t s = src & width_mask;
    uint64_t res = s;
    uint8_t cf = 0U;
    if (n < bits) {
        res = s & ((1ULL << n) - 1ULL);
    } else {
        cf = 1U;
    }
    fl.cf = cf;
    fl.zf = static_cast<uint8_t>(res == 0ULL);
    fl.sf = static_cast<uint8_t>(((res >> (bits - 1U)) & 1ULL) != 0ULL);
    fl.of = 0U;
    return res;
}

template <typename T>
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE Flags shld_flags(T dst, T src, unsigned cnt, Flags prev, T& out) noexcept {
    constexpr unsigned bits = sizeof(T) * 8U;
    constexpr unsigned mask = (bits == 64U) ? 63U : 31U;
    const unsigned sh = cnt & mask;
    if (sh == 0U) {
        out = dst;
        return prev;
    }
    const T msb_mask = static_cast<T>(T(1) << (bits - 1U));
    if (sh >= bits) {
        out = T(0);
        return Flags{0, 1, 0, 0, 1};
    }
    const T res = static_cast<T>(static_cast<T>(dst << sh) | static_cast<T>(src >> (bits - sh)));
    out = res;
    const uint8_t cf = static_cast<uint8_t>((static_cast<uint64_t>(dst) >> (bits - sh)) & 1ULL);
    const uint8_t sf = static_cast<uint8_t>((res & msb_mask) != 0);
    const uint8_t of = (sh == 1U) ? static_cast<uint8_t>(((dst ^ res) & msb_mask) != 0) : prev.of;
    return Flags{cf, static_cast<uint8_t>(res == 0), sf, of, parity8(static_cast<uint8_t>(res & 0xFFU))};
}

template <typename T>
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE Flags shrd_flags(T dst, T src, unsigned cnt, Flags prev, T& out) noexcept {
    constexpr unsigned bits = sizeof(T) * 8U;
    constexpr unsigned mask = (bits == 64U) ? 63U : 31U;
    const unsigned sh = cnt & mask;
    if (sh == 0U) {
        out = dst;
        return prev;
    }
    const T msb_mask = static_cast<T>(T(1) << (bits - 1U));
    if (sh >= bits) {
        out = T(0);
        return Flags{0, 1, 0, 0, 1};
    }
    const T res = static_cast<T>(static_cast<T>(dst >> sh) | static_cast<T>(src << (bits - sh)));
    out = res;
    const uint8_t cf = static_cast<uint8_t>((static_cast<uint64_t>(dst) >> (sh - 1U)) & 1ULL);
    const uint8_t sf = static_cast<uint8_t>((res & msb_mask) != 0);
    const uint8_t of = (sh == 1U) ? static_cast<uint8_t>(((dst ^ res) & msb_mask) != 0) : prev.of;
    return Flags{cf, static_cast<uint8_t>(res == 0), sf, of, parity8(static_cast<uint8_t>(res & 0xFFU))};
}

template <typename T>
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE Flags lock_xadd_flags(uint64_t addr, T val, T& old_out) noexcept {
    T* p = reinterpret_cast<T*>(static_cast<uintptr_t>(addr));
    const T old = __atomic_fetch_add(p, val, __ATOMIC_SEQ_CST);
    old_out = old;
    T dummy{};
    return add_flags<T>(old, val, dummy);
}

template <typename T>
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE Flags lock_sub_flags(uint64_t addr, T val) noexcept {
    T* p = reinterpret_cast<T*>(static_cast<uintptr_t>(addr));
    const T old = __atomic_fetch_sub(p, val, __ATOMIC_SEQ_CST);
    return cmp_flags<T>(old, val);
}

template <typename T>
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE Flags lock_incdec_flags(uint64_t addr, bool is_dec, Flags prev) noexcept {
    T* p = reinterpret_cast<T*>(static_cast<uintptr_t>(addr));
    T dummy{};
    if (is_dec) {
        const T old = __atomic_fetch_sub(p, T(1), __ATOMIC_SEQ_CST);
        return dec_flags<T>(old, prev, dummy);
    }
    const T old = __atomic_fetch_add(p, T(1), __ATOMIC_SEQ_CST);
    return inc_flags<T>(old, prev, dummy);
}

template <typename T>
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE Flags lock_logic_flags(uint64_t addr, T val, int kind) noexcept {
    T* p = reinterpret_cast<T*>(static_cast<uintptr_t>(addr));
    T old = T(0);
    T res = T(0);
    if (kind == 0) {
        old = __atomic_fetch_and(p, val, __ATOMIC_SEQ_CST);
        res = static_cast<T>(old & val);
    } else if (kind == 1) {
        old = __atomic_fetch_or(p, val, __ATOMIC_SEQ_CST);
        res = static_cast<T>(old | val);
    } else {
        old = __atomic_fetch_xor(p, val, __ATOMIC_SEQ_CST);
        res = static_cast<T>(old ^ val);
    }
    return logic_flags<T>(res);
}

template <typename T>
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE Flags lock_cmpxchg_flags(uint64_t addr, T desired, T& eax_io) noexcept {
    T* p = reinterpret_cast<T*>(static_cast<uintptr_t>(addr));
    T expected = eax_io;
    const bool ok = __atomic_compare_exchange_n(p, &expected, desired, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    const Flags fl = cmp_flags<T>(eax_io, expected);
    if (!ok) {
        eax_io = expected;
    }
    return fl;
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m256i ymm_load256(uint64_t addr) noexcept {
    __m256i v{};
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<uintptr_t>(addr)), 32);
    return v;
}

X64MATCH_V7_ALWAYS_INLINE void ymm_store256(uint64_t addr, __m256i y) noexcept {
    std::memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(addr)), &y, 32);
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m256 as_ps256(__m256i y) noexcept { return _mm256_castsi256_ps(y); }
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m256i from_ps256(__m256 y) noexcept { return _mm256_castps_si256(y); }
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m256d as_pd256(__m256i y) noexcept { return _mm256_castsi256_pd(y); }
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m256i from_pd256(__m256d y) noexcept { return _mm256_castpd_si256(y); }
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m128i ymm_lo128(__m256i y) noexcept { return _mm256_castsi256_si128(y); }
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m256i ymm_zext_lo128(__m128i x) noexcept { return _mm256_zextsi128_si256(x); }
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m256i ymm_set_lo128(__m256i y, __m128i x) noexcept { return _mm256_inserti128_si256(y, x, 0); }

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m256i ymm_bcast_ss_mem(uint64_t addr) noexcept {
    float v = 0.0f;
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<uintptr_t>(addr)), 4);
    return _mm256_castps_si256(_mm256_set1_ps(v));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m256i ymm_bcast_sd_mem(uint64_t addr) noexcept {
    double v = 0.0;
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<uintptr_t>(addr)), 8);
    return _mm256_castpd_si256(_mm256_set1_pd(v));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m256i ymm_bcast_i128_mem(uint64_t addr) noexcept {
    __m128i v{};
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<uintptr_t>(addr)), 16);
    return _mm256_set_m128i(v, v);
}

}  // namespace x64match::phase5_dag

// Win64-MSVC C++20 runtime helpers for Phase 5D Unified CFG lifting (cycles + cold-layout DAGs).
// Freestanding-safe (-Wall -Wextra -Wpedantic -Werror), zero local includes, zero X64MATCH_V7_ALWAYS_INLINE asm.


namespace x64match::phase5_cfg {

[[noreturn]] X64MATCH_V7_ALWAYS_INLINE void trap_unreachable() noexcept {
    __builtin_trap();
}

X64MATCH_V7_ALWAYS_INLINE void cpu_pause() noexcept {
    _mm_pause();
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m128i maskload_epi32(uint64_t addr, __m128i mask) noexcept {
    return _mm_maskload_epi32(reinterpret_cast<const int*>(static_cast<uintptr_t>(addr)), mask);
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m256i maskload256_epi32(uint64_t addr, __m256i mask) noexcept {
    return _mm256_maskload_epi32(reinterpret_cast<const int*>(static_cast<uintptr_t>(addr)), mask);
}

X64MATCH_V7_ALWAYS_INLINE void maskstore_epi32(uint64_t addr, __m128i mask, __m128i val) noexcept {
    _mm_maskstore_epi32(reinterpret_cast<int*>(static_cast<uintptr_t>(addr)), mask, val);
}

X64MATCH_V7_ALWAYS_INLINE void maskstore256_epi32(uint64_t addr, __m256i mask, __m256i val) noexcept {
    _mm256_maskstore_epi32(reinterpret_cast<int*>(static_cast<uintptr_t>(addr)), mask, val);
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m128i maskload_epi64(uint64_t addr, __m128i mask) noexcept {
    return _mm_maskload_epi64(reinterpret_cast<const long long*>(static_cast<uintptr_t>(addr)), mask);
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m256i maskload256_epi64(uint64_t addr, __m256i mask) noexcept {
    return _mm256_maskload_epi64(reinterpret_cast<const long long*>(static_cast<uintptr_t>(addr)), mask);
}

X64MATCH_V7_ALWAYS_INLINE void maskstore_epi64(uint64_t addr, __m128i mask, __m128i val) noexcept {
    _mm_maskstore_epi64(reinterpret_cast<long long*>(static_cast<uintptr_t>(addr)), mask, val);
}

X64MATCH_V7_ALWAYS_INLINE void maskstore256_epi64(uint64_t addr, __m256i mask, __m256i val) noexcept {
    _mm256_maskstore_epi64(reinterpret_cast<long long*>(static_cast<uintptr_t>(addr)), mask, val);
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m128i maskload_ps(uint64_t addr, __m128i mask) noexcept {
    return _mm_castps_si128(_mm_maskload_ps(reinterpret_cast<const float*>(static_cast<uintptr_t>(addr)), mask));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m256i maskload256_ps(uint64_t addr, __m256i mask) noexcept {
    return _mm256_castps_si256(_mm256_maskload_ps(reinterpret_cast<const float*>(static_cast<uintptr_t>(addr)), mask));
}

X64MATCH_V7_ALWAYS_INLINE void maskstore_ps(uint64_t addr, __m128i mask, __m128i val) noexcept {
    _mm_maskstore_ps(reinterpret_cast<float*>(static_cast<uintptr_t>(addr)), mask, _mm_castsi128_ps(val));
}

X64MATCH_V7_ALWAYS_INLINE void maskstore256_ps(uint64_t addr, __m256i mask, __m256i val) noexcept {
    _mm256_maskstore_ps(reinterpret_cast<float*>(static_cast<uintptr_t>(addr)), mask, _mm256_castsi256_ps(val));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m128i maskload_pd(uint64_t addr, __m128i mask) noexcept {
    return _mm_castpd_si128(_mm_maskload_pd(reinterpret_cast<const double*>(static_cast<uintptr_t>(addr)), mask));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m256i maskload256_pd(uint64_t addr, __m256i mask) noexcept {
    return _mm256_castpd_si256(_mm256_maskload_pd(reinterpret_cast<const double*>(static_cast<uintptr_t>(addr)), mask));
}

X64MATCH_V7_ALWAYS_INLINE void maskstore_pd(uint64_t addr, __m128i mask, __m128i val) noexcept {
    _mm_maskstore_pd(reinterpret_cast<double*>(static_cast<uintptr_t>(addr)), mask, _mm_castsi128_pd(val));
}

X64MATCH_V7_ALWAYS_INLINE void maskstore256_pd(uint64_t addr, __m256i mask, __m256i val) noexcept {
    _mm256_maskstore_pd(reinterpret_cast<double*>(static_cast<uintptr_t>(addr)), mask, _mm256_castsi256_pd(val));
}

}  // namespace x64match::phase5_cfg

// Win64-MSVC C++20 runtime helpers for Phase 5I CFG v5 lifting (lzcnt, vpsadbw).
// Freestanding-safe (-Wall -Wextra -Wpedantic -Werror), zero local includes, zero X64MATCH_V7_ALWAYS_INLINE asm.


namespace x64match::phase5_v5 {

// Workaround for LLVM 23.1.0 X86 backend over-eager folding of (r & ~0xFFULL) | byte
// into movzbl when rewriting rax from [rax + idx].
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE uint64_t write_lo8(uint64_t reg, uint8_t val) noexcept {
    return reg ^ ((reg ^ static_cast<uint64_t>(val)) & 0xFFULL);
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE uint16_t lzcnt16(uint16_t v, x64match::phase5_dag::Flags& fl) noexcept {
    const uint16_t res = (v == 0U)
        ? 16U
        : static_cast<uint16_t>(__builtin_clz(static_cast<uint32_t>(v) << 16));
    fl.cf = static_cast<uint8_t>(v == 0U);
    fl.zf = static_cast<uint8_t>(res == 0U);
    fl.sf = 0U;
    fl.of = 0U;
    fl.pf = 0U;
    return res;
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE uint32_t lzcnt32(uint32_t v, x64match::phase5_dag::Flags& fl) noexcept {
    const uint32_t res = (v == 0U) ? 32U : static_cast<uint32_t>(__builtin_clz(v));
    fl.cf = static_cast<uint8_t>(v == 0U);
    fl.zf = static_cast<uint8_t>(res == 0U);
    fl.sf = 0U;
    fl.of = 0U;
    fl.pf = 0U;
    return res;
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE uint64_t lzcnt64(uint64_t v, x64match::phase5_dag::Flags& fl) noexcept {
    const uint64_t res = (v == 0ULL) ? 64ULL : static_cast<uint64_t>(__builtin_clzll(v));
    fl.cf = static_cast<uint8_t>(v == 0ULL);
    fl.zf = static_cast<uint8_t>(res == 0ULL);
    fl.sf = 0U;
    fl.of = 0U;
    fl.pf = 0U;
    return res;
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m128i sad_epu8_128(__m128i a, __m128i b) noexcept {
    return _mm_sad_epu8(a, b);
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m256i sad_epu8_256(__m256i a, __m256i b) noexcept {
    return _mm256_sad_epu8(a, b);
}

// Exact x86-64 hardware FMA3 quiet-NaN propagation (no operand sign flip on vfnmadd* / vfnmsub*).
[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m128 fnmadd_ps(__m128 a, __m128 b, __m128 c) noexcept {
    const __m128 res = _mm_fnmadd_ps(a, b, c);
    const __m128 qnan = _mm_castsi128_ps(_mm_set1_epi32(0x00400000));
    const __m128 a_q = _mm_or_ps(a, qnan);
    const __m128 b_q = _mm_or_ps(b, qnan);
    const __m128 out_b = _mm_blendv_ps(res, b_q, _mm_cmpunord_ps(b, b));
    return _mm_blendv_ps(out_b, a_q, _mm_cmpunord_ps(a, a));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m128 fnmadd_ss(__m128 a, __m128 b, __m128 c) noexcept {
    const __m128 res = _mm_fnmadd_ss(a, b, c);
    const __m128 qnan = _mm_castsi128_ps(_mm_set1_epi32(0x00400000));
    const __m128 a_q = _mm_or_ps(a, qnan);
    const __m128 b_q = _mm_or_ps(b, qnan);
    const __m128 out_b = _mm_blendv_ps(res, b_q, _mm_cmpunord_ss(b, b));
    return _mm_move_ss(res, _mm_blendv_ps(out_b, a_q, _mm_cmpunord_ss(a, a)));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m128d fnmadd_pd(__m128d a, __m128d b, __m128d c) noexcept {
    const __m128d res = _mm_fnmadd_pd(a, b, c);
    const __m128d qnan = _mm_castsi128_pd(_mm_set1_epi64x(0x0008000000000000LL));
    const __m128d a_q = _mm_or_pd(a, qnan);
    const __m128d b_q = _mm_or_pd(b, qnan);
    const __m128d out_b = _mm_blendv_pd(res, b_q, _mm_cmpunord_pd(b, b));
    return _mm_blendv_pd(out_b, a_q, _mm_cmpunord_pd(a, a));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m128d fnmadd_sd(__m128d a, __m128d b, __m128d c) noexcept {
    const __m128d res = _mm_fnmadd_sd(a, b, c);
    const __m128d qnan = _mm_castsi128_pd(_mm_set1_epi64x(0x0008000000000000LL));
    const __m128d a_q = _mm_or_pd(a, qnan);
    const __m128d b_q = _mm_or_pd(b, qnan);
    const __m128d out_b = _mm_blendv_pd(res, b_q, _mm_cmpunord_sd(b, b));
    return _mm_move_sd(res, _mm_blendv_pd(out_b, a_q, _mm_cmpunord_sd(a, a)));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m256 fnmadd256_ps(__m256 a, __m256 b, __m256 c) noexcept {
    const __m256 res = _mm256_fnmadd_ps(a, b, c);
    const __m256 qnan = _mm256_castsi256_ps(_mm256_set1_epi32(0x00400000));
    const __m256 a_q = _mm256_or_ps(a, qnan);
    const __m256 b_q = _mm256_or_ps(b, qnan);
    const __m256 out_b = _mm256_blendv_ps(res, b_q, _mm256_cmp_ps(b, b, _CMP_UNORD_Q));
    return _mm256_blendv_ps(out_b, a_q, _mm256_cmp_ps(a, a, _CMP_UNORD_Q));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m256d fnmadd256_pd(__m256d a, __m256d b, __m256d c) noexcept {
    const __m256d res = _mm256_fnmadd_pd(a, b, c);
    const __m256d qnan = _mm256_castsi256_pd(_mm256_set1_epi64x(0x0008000000000000LL));
    const __m256d a_q = _mm256_or_pd(a, qnan);
    const __m256d b_q = _mm256_or_pd(b, qnan);
    const __m256d out_b = _mm256_blendv_pd(res, b_q, _mm256_cmp_pd(b, b, _CMP_UNORD_Q));
    return _mm256_blendv_pd(out_b, a_q, _mm256_cmp_pd(a, a, _CMP_UNORD_Q));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m128 fnmsub_ps(__m128 a, __m128 b, __m128 c) noexcept {
    const __m128 res = _mm_fnmsub_ps(a, b, c);
    const __m128 qnan = _mm_castsi128_ps(_mm_set1_epi32(0x00400000));
    const __m128 a_q = _mm_or_ps(a, qnan);
    const __m128 b_q = _mm_or_ps(b, qnan);
    const __m128 out_b = _mm_blendv_ps(res, b_q, _mm_cmpunord_ps(b, b));
    return _mm_blendv_ps(out_b, a_q, _mm_cmpunord_ps(a, a));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m128 fnmsub_ss(__m128 a, __m128 b, __m128 c) noexcept {
    const __m128 res = _mm_fnmsub_ss(a, b, c);
    const __m128 qnan = _mm_castsi128_ps(_mm_set1_epi32(0x00400000));
    const __m128 a_q = _mm_or_ps(a, qnan);
    const __m128 b_q = _mm_or_ps(b, qnan);
    const __m128 out_b = _mm_blendv_ps(res, b_q, _mm_cmpunord_ss(b, b));
    return _mm_move_ss(res, _mm_blendv_ps(out_b, a_q, _mm_cmpunord_ss(a, a)));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m128d fnmsub_pd(__m128d a, __m128d b, __m128d c) noexcept {
    const __m128d res = _mm_fnmsub_pd(a, b, c);
    const __m128d qnan = _mm_castsi128_pd(_mm_set1_epi64x(0x0008000000000000LL));
    const __m128d a_q = _mm_or_pd(a, qnan);
    const __m128d b_q = _mm_or_pd(b, qnan);
    const __m128d out_b = _mm_blendv_pd(res, b_q, _mm_cmpunord_pd(b, b));
    return _mm_blendv_pd(out_b, a_q, _mm_cmpunord_pd(a, a));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m128d fnmsub_sd(__m128d a, __m128d b, __m128d c) noexcept {
    const __m128d res = _mm_fnmsub_sd(a, b, c);
    const __m128d qnan = _mm_castsi128_pd(_mm_set1_epi64x(0x0008000000000000LL));
    const __m128d a_q = _mm_or_pd(a, qnan);
    const __m128d b_q = _mm_or_pd(b, qnan);
    const __m128d out_b = _mm_blendv_pd(res, b_q, _mm_cmpunord_sd(b, b));
    return _mm_move_sd(res, _mm_blendv_pd(out_b, a_q, _mm_cmpunord_sd(a, a)));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m256 fnmsub256_ps(__m256 a, __m256 b, __m256 c) noexcept {
    const __m256 res = _mm256_fnmsub_ps(a, b, c);
    const __m256 qnan = _mm256_castsi256_ps(_mm256_set1_epi32(0x00400000));
    const __m256 a_q = _mm256_or_ps(a, qnan);
    const __m256 b_q = _mm256_or_ps(b, qnan);
    const __m256 out_b = _mm256_blendv_ps(res, b_q, _mm256_cmp_ps(b, b, _CMP_UNORD_Q));
    return _mm256_blendv_ps(out_b, a_q, _mm256_cmp_ps(a, a, _CMP_UNORD_Q));
}

[[nodiscard]] X64MATCH_V7_ALWAYS_INLINE __m256d fnmsub256_pd(__m256d a, __m256d b, __m256d c) noexcept {
    const __m256d res = _mm256_fnmsub_pd(a, b, c);
    const __m256d qnan = _mm256_castsi256_pd(_mm256_set1_epi64x(0x0008000000000000LL));
    const __m256d a_q = _mm256_or_pd(a, qnan);
    const __m256d b_q = _mm256_or_pd(b, qnan);
    const __m256d out_b = _mm256_blendv_pd(res, b_q, _mm256_cmp_pd(b, b, _CMP_UNORD_Q));
    return _mm256_blendv_pd(out_b, a_q, _mm256_cmp_pd(a, a, _CMP_UNORD_Q));
}

}  // namespace x64match::phase5_v5

#endif  // X64MATCH_V7_COMMON_HPP
