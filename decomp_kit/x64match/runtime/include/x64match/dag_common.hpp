#pragma once
// Win64-MSVC C++20 runtime helpers for Phase 5B Acyclic-DAG deterministic lifting.
// Freestanding-safe (-Wall -Wextra -Wpedantic -Werror), zero local includes, zero inline asm.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <x64match/straightline_common.hpp>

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

[[nodiscard]] inline uint8_t parity8(uint8_t v) noexcept {
    v ^= static_cast<uint8_t>(v >> 4);
    v ^= static_cast<uint8_t>(v >> 2);
    v ^= static_cast<uint8_t>(v >> 1);
    return static_cast<uint8_t>((v & 1U) ^ 1U);
}

template <typename T>
[[nodiscard]] inline Flags logic_flags(T res) noexcept {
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
[[nodiscard]] inline Flags cmp_flags(T lhs, T rhs) noexcept {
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
[[nodiscard]] inline Flags add_flags(T lhs, T rhs, T& out) noexcept {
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
[[nodiscard]] inline Flags sub_flags(T lhs, T rhs, T& out) noexcept {
    out = static_cast<T>(lhs - rhs);
    return cmp_flags<T>(lhs, rhs);
}

template <typename T>
[[nodiscard]] inline Flags adc_flags(T lhs, T rhs, uint8_t cf_in, T& out) noexcept {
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
[[nodiscard]] inline Flags sbb_flags(T lhs, T rhs, uint8_t cf_in, T& out) noexcept {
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
[[nodiscard]] inline Flags inc_flags(T val, Flags prev, T& out) noexcept {
    T dummy{};
    Flags f = add_flags<T>(val, T(1), dummy);
    out = dummy;
    f.cf = prev.cf;
    return f;
}

template <typename T>
[[nodiscard]] inline Flags dec_flags(T val, Flags prev, T& out) noexcept {
    Flags f = sub_flags<T>(val, T(1), out);
    f.cf = prev.cf;
    return f;
}

template <typename T>
[[nodiscard]] inline Flags neg_flags(T val, T& out) noexcept {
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
[[nodiscard]] inline T sar_x(T val, unsigned cnt) noexcept {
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
[[nodiscard]] inline T rotl_x(T val, unsigned cnt) noexcept {
    constexpr unsigned bits = sizeof(T) * 8U;
    const unsigned sh = cnt & ((bits == 64U) ? 63U : 31U);
    const unsigned r = sh % bits;
    if (r == 0U) return val;
    return static_cast<T>((val << r) | (val >> (bits - r)));
}

template <typename T>
[[nodiscard]] inline T rotr_x(T val, unsigned cnt) noexcept {
    constexpr unsigned bits = sizeof(T) * 8U;
    const unsigned sh = cnt & ((bits == 64U) ? 63U : 31U);
    const unsigned r = sh % bits;
    if (r == 0U) return val;
    return static_cast<T>((val >> r) | (val << (bits - r)));
}

[[nodiscard]] inline Flags bt_flags(uint64_t val, uint64_t bit_idx, Flags prev, unsigned width_bits) noexcept {
    prev.cf = static_cast<uint8_t>((val >> (bit_idx & (width_bits - 1U))) & 1ULL);
    return prev;
}

template <typename T>
[[nodiscard]] inline Flags shl_flags(T val, unsigned cnt, Flags prev, T& out) noexcept {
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
[[nodiscard]] inline Flags shr_flags(T val, unsigned cnt, Flags prev, T& out) noexcept {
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
[[nodiscard]] inline Flags sar_flags(T val, unsigned cnt, Flags prev, T& out) noexcept {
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

[[nodiscard]] inline Flags ucomiss_flags(__m128i a, __m128i b) noexcept {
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

[[nodiscard]] inline Flags ucomisd_flags(__m128i a, __m128i b) noexcept {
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

[[nodiscard]] inline bool cc_o(Flags f) noexcept { return f.of != 0; }
[[nodiscard]] inline bool cc_no(Flags f) noexcept { return f.of == 0; }
[[nodiscard]] inline bool cc_b(Flags f) noexcept { return f.cf != 0; }
[[nodiscard]] inline bool cc_ae(Flags f) noexcept { return f.cf == 0; }
[[nodiscard]] inline bool cc_e(Flags f) noexcept { return f.zf != 0; }
[[nodiscard]] inline bool cc_ne(Flags f) noexcept { return f.zf == 0; }
[[nodiscard]] inline bool cc_be(Flags f) noexcept { return (f.cf | f.zf) != 0; }
[[nodiscard]] inline bool cc_a(Flags f) noexcept { return f.cf == 0 && f.zf == 0; }
[[nodiscard]] inline bool cc_s(Flags f) noexcept { return f.sf != 0; }
[[nodiscard]] inline bool cc_ns(Flags f) noexcept { return f.sf == 0; }
[[nodiscard]] inline bool cc_p(Flags f) noexcept { return f.pf != 0; }
[[nodiscard]] inline bool cc_np(Flags f) noexcept { return f.pf == 0; }
[[nodiscard]] inline bool cc_l(Flags f) noexcept { return f.sf != f.of; }
[[nodiscard]] inline bool cc_ge(Flags f) noexcept { return f.sf == f.of; }
[[nodiscard]] inline bool cc_le(Flags f) noexcept { return f.zf != 0 || f.sf != f.of; }
[[nodiscard]] inline bool cc_g(Flags f) noexcept { return f.zf == 0 && f.sf == f.of; }

[[nodiscard]] inline uint64_t mul64_step(uint64_t a, uint64_t b, uint64_t& hi_out) noexcept {
    const u128_t prod = static_cast<u128_t>(a) * static_cast<u128_t>(b);
    hi_out = static_cast<uint64_t>(prod >> 64);
    return static_cast<uint64_t>(prod);
}

[[nodiscard]] inline uint64_t imul64_step(int64_t a, int64_t b, uint64_t& hi_out) noexcept {
    const i128_t prod = static_cast<i128_t>(a) * static_cast<i128_t>(b);
    hi_out = static_cast<uint64_t>(static_cast<u128_t>(prod) >> 64);
    return static_cast<uint64_t>(prod);
}

[[nodiscard]] inline uint64_t div64_step(uint64_t lo, uint64_t hi, uint64_t divisor, uint64_t& rem_out) noexcept {
    const u128_t num = (static_cast<u128_t>(hi) << 64) | static_cast<u128_t>(lo);
    rem_out = static_cast<uint64_t>(num % static_cast<u128_t>(divisor));
    return static_cast<uint64_t>(num / static_cast<u128_t>(divisor));
}

[[nodiscard]] inline uint64_t idiv64_step(uint64_t lo, uint64_t hi, int64_t divisor, uint64_t& rem_out) noexcept {
    const i128_t num = static_cast<i128_t>((static_cast<u128_t>(hi) << 64) | static_cast<u128_t>(lo));
    rem_out = static_cast<uint64_t>(static_cast<int64_t>(num % static_cast<i128_t>(divisor)));
    return static_cast<uint64_t>(static_cast<int64_t>(num / static_cast<i128_t>(divisor)));
}

[[nodiscard]] inline uint64_t write_lo32(uint64_t val) noexcept {
    return static_cast<uint64_t>(static_cast<uint32_t>(val));
}
[[nodiscard]] inline uint64_t write_lo16(uint64_t reg, uint16_t val) noexcept {
    return (reg & ~0xFFFFULL) | static_cast<uint64_t>(val);
}
[[nodiscard]] inline uint64_t write_lo8(uint64_t reg, uint8_t val) noexcept {
    return (reg & ~0xFFULL) | static_cast<uint64_t>(val);
}
[[nodiscard]] inline uint64_t write_hi8(uint64_t reg, uint8_t val) noexcept {
    return (reg & ~0xFF00ULL) | (static_cast<uint64_t>(val) << 8);
}

[[nodiscard]] inline uint8_t read_hi8(uint64_t reg) noexcept {
    return static_cast<uint8_t>((reg >> 8) & 0xFFU);
}

[[nodiscard]] inline uint32_t bswap32(uint32_t v) noexcept {
    return ((v & 0xFFU) << 24) | ((v & 0xFF00U) << 8) | ((v & 0xFF0000U) >> 8) | ((v & 0xFF000000U) >> 24);
}

[[nodiscard]] inline uint64_t bswap64(uint64_t v) noexcept {
    return (static_cast<uint64_t>(bswap32(static_cast<uint32_t>(v))) << 32) |
           static_cast<uint64_t>(bswap32(static_cast<uint32_t>(v >> 32)));
}

[[nodiscard]] inline uint64_t popcnt_x(uint64_t v, unsigned bits) noexcept {
    const uint64_t mask = (bits == 64U) ? ~0ULL : ((1ULL << bits) - 1ULL);
    return static_cast<uint64_t>(__builtin_popcountll(v & mask));
}

[[nodiscard]] inline uint64_t tzcnt_x(uint64_t v, unsigned bits) noexcept {
    const uint64_t mask = (bits == 64U) ? ~0ULL : ((1ULL << bits) - 1ULL);
    const uint64_t x = v & mask;
    return x == 0 ? static_cast<uint64_t>(bits) : static_cast<uint64_t>(__builtin_ctzll(x));
}

[[nodiscard]] inline uint64_t lzcnt_x(uint64_t v, unsigned bits) noexcept {
    const uint64_t mask = (bits == 64U) ? ~0ULL : ((1ULL << bits) - 1ULL);
    const uint64_t x = v & mask;
    if (x == 0) return static_cast<uint64_t>(bits);
    return static_cast<uint64_t>(__builtin_clzll(x) - (64U - bits));
}

[[nodiscard]] inline uint64_t bextr_x(uint64_t src, uint64_t ctrl, unsigned bits) noexcept {
    const uint64_t mask = (bits == 64U) ? ~0ULL : ((1ULL << bits) - 1ULL);
    const unsigned start = static_cast<unsigned>(ctrl & 0xFFU);
    const unsigned len = static_cast<unsigned>((ctrl >> 8) & 0xFFU);
    if (len == 0U || start >= bits) return 0ULL;
    const uint64_t shifted = (src & mask) >> start;
    if (len >= bits) return shifted;
    return shifted & ((1ULL << len) - 1ULL);
}

[[nodiscard]] inline __m128i xmm_u64x2(uint64_t lo, uint64_t hi) noexcept {
    return _mm_set_epi64x(static_cast<long long>(hi), static_cast<long long>(lo));
}

[[nodiscard]] inline __m128i xmm_f32_scalar(float v) noexcept {
    return _mm_castps_si128(_mm_set_ss(v));
}

[[nodiscard]] inline __m128i xmm_f64_scalar(double v) noexcept {
    return _mm_castpd_si128(_mm_set_sd(v));
}

[[nodiscard]] inline float xmm_to_f32(__m128i x) noexcept {
    return _mm_cvtss_f32(_mm_castsi128_ps(x));
}

[[nodiscard]] inline __m128i xmm_load_ss(uint64_t addr) noexcept {
    float v = 0.0f;
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<uintptr_t>(addr)), 4);
    return _mm_castps_si128(_mm_set_ss(v));
}

[[nodiscard]] inline __m128i xmm_load_sd(uint64_t addr) noexcept {
    double v = 0.0;
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<uintptr_t>(addr)), 8);
    return _mm_castpd_si128(_mm_set_sd(v));
}

[[nodiscard]] inline __m128i xmm_load128(uint64_t addr) noexcept {
    __m128i v{};
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<uintptr_t>(addr)), 16);
    return v;
}

inline void xmm_store32(uint64_t addr, __m128i x) noexcept {
    const uint32_t v = static_cast<uint32_t>(_mm_cvtsi128_si32(x));
    std::memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(addr)), &v, 4);
}

inline void xmm_store64(uint64_t addr, __m128i x) noexcept {
    const uint64_t v = static_cast<uint64_t>(_mm_cvtsi128_si64(x));
    std::memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(addr)), &v, 8);
}

inline void xmm_store128(uint64_t addr, __m128i x) noexcept {
    std::memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(addr)), &x, 16);
}

[[nodiscard]] inline uint64_t xmm_lo64(__m128i x) noexcept {
    return static_cast<uint64_t>(_mm_cvtsi128_si64(x));
}

[[nodiscard]] inline uint64_t xmm_hi64(__m128i x) noexcept {
    return static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_srli_si128(x, 8)));
}

[[nodiscard]] inline __m128i xmm_set_lo64(__m128i dst, uint64_t v) noexcept {
    return _mm_castpd_si128(_mm_move_sd(_mm_castsi128_pd(dst), _mm_castsi128_pd(_mm_cvtsi64_si128(static_cast<long long>(v)))));
}

[[nodiscard]] inline __m128i xmm_set_hi64(__m128i dst, uint64_t v) noexcept {
    return _mm_castpd_si128(_mm_unpacklo_pd(_mm_castsi128_pd(dst), _mm_castsi128_pd(_mm_cvtsi64_si128(static_cast<long long>(v)))));
}

[[nodiscard]] inline __m128 as_ps(__m128i x) noexcept { return _mm_castsi128_ps(x); }
[[nodiscard]] inline __m128i from_ps(__m128 x) noexcept { return _mm_castps_si128(x); }
[[nodiscard]] inline __m128d as_pd(__m128i x) noexcept { return _mm_castsi128_pd(x); }
[[nodiscard]] inline __m128i from_pd(__m128d x) noexcept { return _mm_castpd_si128(x); }

[[nodiscard]] inline __m128i xmm_bcast_ss_mem(uint64_t addr) noexcept {
    float v = 0.0f;
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<uintptr_t>(addr)), 4);
    return _mm_castps_si128(_mm_set1_ps(v));
}

[[nodiscard]] inline __m128i xmm_bcast_sd_mem(uint64_t addr) noexcept {
    double v = 0.0;
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<uintptr_t>(addr)), 8);
    return _mm_castpd_si128(_mm_set1_pd(v));
}

[[nodiscard]] inline __m128i xmm_load32_zero(uint64_t addr) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<uintptr_t>(addr)), 4);
    return _mm_cvtsi32_si128(static_cast<int>(v));
}

[[nodiscard]] inline __m128i xmm_load64_zero(uint64_t addr) noexcept {
    uint64_t v = 0;
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<uintptr_t>(addr)), 8);
    return _mm_cvtsi64_si128(static_cast<long long>(v));
}

[[nodiscard]] inline uint16_t bswap16(uint16_t v) noexcept {
    return static_cast<uint16_t>((v >> 8) | (v << 8));
}

[[nodiscard]] inline uint64_t bzhi_x(uint64_t src, uint64_t idx, unsigned bits, Flags& fl) noexcept {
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
[[nodiscard]] inline Flags shld_flags(T dst, T src, unsigned cnt, Flags prev, T& out) noexcept {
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
[[nodiscard]] inline Flags shrd_flags(T dst, T src, unsigned cnt, Flags prev, T& out) noexcept {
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
[[nodiscard]] inline Flags lock_xadd_flags(uint64_t addr, T val, T& old_out) noexcept {
    T* p = reinterpret_cast<T*>(static_cast<uintptr_t>(addr));
    const T old = __atomic_fetch_add(p, val, __ATOMIC_SEQ_CST);
    old_out = old;
    T dummy{};
    return add_flags<T>(old, val, dummy);
}

template <typename T>
[[nodiscard]] inline Flags lock_sub_flags(uint64_t addr, T val) noexcept {
    T* p = reinterpret_cast<T*>(static_cast<uintptr_t>(addr));
    const T old = __atomic_fetch_sub(p, val, __ATOMIC_SEQ_CST);
    return cmp_flags<T>(old, val);
}

template <typename T>
[[nodiscard]] inline Flags lock_incdec_flags(uint64_t addr, bool is_dec, Flags prev) noexcept {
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
[[nodiscard]] inline Flags lock_logic_flags(uint64_t addr, T val, int kind) noexcept {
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
[[nodiscard]] inline Flags lock_cmpxchg_flags(uint64_t addr, T desired, T& eax_io) noexcept {
    T* p = reinterpret_cast<T*>(static_cast<uintptr_t>(addr));
    T expected = eax_io;
    const bool ok = __atomic_compare_exchange_n(p, &expected, desired, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    const Flags fl = cmp_flags<T>(eax_io, expected);
    if (!ok) {
        eax_io = expected;
    }
    return fl;
}

[[nodiscard]] inline __m256i ymm_load256(uint64_t addr) noexcept {
    __m256i v{};
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<uintptr_t>(addr)), 32);
    return v;
}

inline void ymm_store256(uint64_t addr, __m256i y) noexcept {
    std::memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(addr)), &y, 32);
}

[[nodiscard]] inline __m256 as_ps256(__m256i y) noexcept { return _mm256_castsi256_ps(y); }
[[nodiscard]] inline __m256i from_ps256(__m256 y) noexcept { return _mm256_castps_si256(y); }
[[nodiscard]] inline __m256d as_pd256(__m256i y) noexcept { return _mm256_castsi256_pd(y); }
[[nodiscard]] inline __m256i from_pd256(__m256d y) noexcept { return _mm256_castpd_si256(y); }
[[nodiscard]] inline __m128i ymm_lo128(__m256i y) noexcept { return _mm256_castsi256_si128(y); }
[[nodiscard]] inline __m256i ymm_zext_lo128(__m128i x) noexcept { return _mm256_zextsi128_si256(x); }
[[nodiscard]] inline __m256i ymm_set_lo128(__m256i y, __m128i x) noexcept { return _mm256_inserti128_si256(y, x, 0); }

[[nodiscard]] inline __m256i ymm_bcast_ss_mem(uint64_t addr) noexcept {
    float v = 0.0f;
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<uintptr_t>(addr)), 4);
    return _mm256_castps_si256(_mm256_set1_ps(v));
}

[[nodiscard]] inline __m256i ymm_bcast_sd_mem(uint64_t addr) noexcept {
    double v = 0.0;
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<uintptr_t>(addr)), 8);
    return _mm256_castpd_si256(_mm256_set1_pd(v));
}

[[nodiscard]] inline __m256i ymm_bcast_i128_mem(uint64_t addr) noexcept {
    __m128i v{};
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<uintptr_t>(addr)), 16);
    return _mm256_set_m128i(v, v);
}

}  // namespace x64match::phase5_dag
