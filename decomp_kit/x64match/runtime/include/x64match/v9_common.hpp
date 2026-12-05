#ifndef X64MATCH_V9_COMMON_HPP
#define X64MATCH_V9_COMMON_HPP
// Isolated Win64-MSVC C++20 runtime helpers for Phase 5 v9 (win64_v9 cache domain).
// Extends v7_common.hpp with exact x86-64 hardware form-specific FMA3 NaN priority
// across all 132/213/231 fmadd/fmsub/fnmadd/fnmsub variants (no NaN sign-bit flip).

#include "x64match/v7_common.hpp"

#if defined(__clang__) || defined(__GNUC__)
#define X64MATCH_V9_ALWAYS_INLINE __attribute__((always_inline)) inline
#else
#define X64MATCH_V9_ALWAYS_INLINE inline
#endif

namespace x64match::phase5_v9 {

namespace detail {

template <bool NegM1, bool NegAdd>
[[nodiscard]] X64MATCH_V9_ALWAYS_INLINE __m128 fma_core_ps(__m128 m1, __m128 m2, __m128 add) noexcept {
    __m128 res;
    if constexpr (!NegM1 && !NegAdd) {
        res = _mm_fmadd_ps(m1, m2, add);
    } else if constexpr (!NegM1 && NegAdd) {
        res = _mm_fmsub_ps(m1, m2, add);
    } else if constexpr (NegM1 && !NegAdd) {
        res = _mm_fnmadd_ps(m1, m2, add);
    } else {
        res = _mm_fnmsub_ps(m1, m2, add);
    }
    const __m128 qnan = _mm_castsi128_ps(_mm_set1_epi32(0x00400000));
    const __m128 m1_q = _mm_or_ps(m1, qnan);
    const __m128 m2_q = _mm_or_ps(m2, qnan);
    const __m128 add_q = _mm_or_ps(add, qnan);
    __m128 out = _mm_blendv_ps(res, add_q, _mm_cmpunord_ps(add, add));
    out = _mm_blendv_ps(out, m2_q, _mm_cmpunord_ps(m2, m2));
    return _mm_blendv_ps(out, m1_q, _mm_cmpunord_ps(m1, m1));
}

template <bool NegM1, bool NegAdd>
[[nodiscard]] X64MATCH_V9_ALWAYS_INLINE __m128 fma_core_ss(__m128 op0, __m128 m1, __m128 m2, __m128 add) noexcept {
    __m128 res;
    if constexpr (!NegM1 && !NegAdd) {
        res = _mm_fmadd_ss(m1, m2, add);
    } else if constexpr (!NegM1 && NegAdd) {
        res = _mm_fmsub_ss(m1, m2, add);
    } else if constexpr (NegM1 && !NegAdd) {
        res = _mm_fnmadd_ss(m1, m2, add);
    } else {
        res = _mm_fnmsub_ss(m1, m2, add);
    }
    const __m128 qnan = _mm_castsi128_ps(_mm_set1_epi32(0x00400000));
    const __m128 m1_q = _mm_or_ps(m1, qnan);
    const __m128 m2_q = _mm_or_ps(m2, qnan);
    const __m128 add_q = _mm_or_ps(add, qnan);
    __m128 out = _mm_blendv_ps(res, add_q, _mm_cmpunord_ss(add, add));
    out = _mm_blendv_ps(out, m2_q, _mm_cmpunord_ss(m2, m2));
    out = _mm_blendv_ps(out, m1_q, _mm_cmpunord_ss(m1, m1));
    return _mm_move_ss(op0, out);
}

template <bool NegM1, bool NegAdd>
[[nodiscard]] X64MATCH_V9_ALWAYS_INLINE __m128d fma_core_pd(__m128d m1, __m128d m2, __m128d add) noexcept {
    __m128d res;
    if constexpr (!NegM1 && !NegAdd) {
        res = _mm_fmadd_pd(m1, m2, add);
    } else if constexpr (!NegM1 && NegAdd) {
        res = _mm_fmsub_pd(m1, m2, add);
    } else if constexpr (NegM1 && !NegAdd) {
        res = _mm_fnmadd_pd(m1, m2, add);
    } else {
        res = _mm_fnmsub_pd(m1, m2, add);
    }
    const __m128d qnan = _mm_castsi128_pd(_mm_set1_epi64x(0x0008000000000000LL));
    const __m128d m1_q = _mm_or_pd(m1, qnan);
    const __m128d m2_q = _mm_or_pd(m2, qnan);
    const __m128d add_q = _mm_or_pd(add, qnan);
    __m128d out = _mm_blendv_pd(res, add_q, _mm_cmpunord_pd(add, add));
    out = _mm_blendv_pd(out, m2_q, _mm_cmpunord_pd(m2, m2));
    return _mm_blendv_pd(out, m1_q, _mm_cmpunord_pd(m1, m1));
}

template <bool NegM1, bool NegAdd>
[[nodiscard]] X64MATCH_V9_ALWAYS_INLINE __m128d fma_core_sd(__m128d op0, __m128d m1, __m128d m2, __m128d add) noexcept {
    __m128d res;
    if constexpr (!NegM1 && !NegAdd) {
        res = _mm_fmadd_sd(m1, m2, add);
    } else if constexpr (!NegM1 && NegAdd) {
        res = _mm_fmsub_sd(m1, m2, add);
    } else if constexpr (NegM1 && !NegAdd) {
        res = _mm_fnmadd_sd(m1, m2, add);
    } else {
        res = _mm_fnmsub_sd(m1, m2, add);
    }
    const __m128d qnan = _mm_castsi128_pd(_mm_set1_epi64x(0x0008000000000000LL));
    const __m128d m1_q = _mm_or_pd(m1, qnan);
    const __m128d m2_q = _mm_or_pd(m2, qnan);
    const __m128d add_q = _mm_or_pd(add, qnan);
    __m128d out = _mm_blendv_pd(res, add_q, _mm_cmpunord_sd(add, add));
    out = _mm_blendv_pd(out, m2_q, _mm_cmpunord_sd(m2, m2));
    out = _mm_blendv_pd(out, m1_q, _mm_cmpunord_sd(m1, m1));
    return _mm_move_sd(op0, out);
}

template <bool NegM1, bool NegAdd>
[[nodiscard]] X64MATCH_V9_ALWAYS_INLINE __m256 fma_core256_ps(__m256 m1, __m256 m2, __m256 add) noexcept {
    __m256 res;
    if constexpr (!NegM1 && !NegAdd) {
        res = _mm256_fmadd_ps(m1, m2, add);
    } else if constexpr (!NegM1 && NegAdd) {
        res = _mm256_fmsub_ps(m1, m2, add);
    } else if constexpr (NegM1 && !NegAdd) {
        res = _mm256_fnmadd_ps(m1, m2, add);
    } else {
        res = _mm256_fnmsub_ps(m1, m2, add);
    }
    const __m256 qnan = _mm256_castsi256_ps(_mm256_set1_epi32(0x00400000));
    const __m256 m1_q = _mm256_or_ps(m1, qnan);
    const __m256 m2_q = _mm256_or_ps(m2, qnan);
    const __m256 add_q = _mm256_or_ps(add, qnan);
    __m256 out = _mm256_blendv_ps(res, add_q, _mm256_cmp_ps(add, add, _CMP_UNORD_Q));
    out = _mm256_blendv_ps(out, m2_q, _mm256_cmp_ps(m2, m2, _CMP_UNORD_Q));
    return _mm256_blendv_ps(out, m1_q, _mm256_cmp_ps(m1, m1, _CMP_UNORD_Q));
}

template <bool NegM1, bool NegAdd>
[[nodiscard]] X64MATCH_V9_ALWAYS_INLINE __m256d fma_core256_pd(__m256d m1, __m256d m2, __m256d add) noexcept {
    __m256d res;
    if constexpr (!NegM1 && !NegAdd) {
        res = _mm256_fmadd_pd(m1, m2, add);
    } else if constexpr (!NegM1 && NegAdd) {
        res = _mm256_fmsub_pd(m1, m2, add);
    } else if constexpr (NegM1 && !NegAdd) {
        res = _mm256_fnmadd_pd(m1, m2, add);
    } else {
        res = _mm256_fnmsub_pd(m1, m2, add);
    }
    const __m256d qnan = _mm256_castsi256_pd(_mm256_set1_epi64x(0x0008000000000000LL));
    const __m256d m1_q = _mm256_or_pd(m1, qnan);
    const __m256d m2_q = _mm256_or_pd(m2, qnan);
    const __m256d add_q = _mm256_or_pd(add, qnan);
    __m256d out = _mm256_blendv_pd(res, add_q, _mm256_cmp_pd(add, add, _CMP_UNORD_Q));
    out = _mm256_blendv_pd(out, m2_q, _mm256_cmp_pd(m2, m2, _CMP_UNORD_Q));
    return _mm256_blendv_pd(out, m1_q, _mm256_cmp_pd(m1, m1, _CMP_UNORD_Q));
}

}  // namespace detail

#define X64MATCH_V9_DEFINE_FMA3_FORM(NAME, NEG_M1, NEG_ADD, E1, E2, E3) \
    [[nodiscard]] X64MATCH_V9_ALWAYS_INLINE __m128 NAME##_ps(__m128 op0, __m128 op1, __m128 op2) noexcept { \
        return detail::fma_core_ps<NEG_M1, NEG_ADD>(E1, E2, E3); \
    } \
    [[nodiscard]] X64MATCH_V9_ALWAYS_INLINE __m128 NAME##_ss(__m128 op0, __m128 op1, __m128 op2) noexcept { \
        return detail::fma_core_ss<NEG_M1, NEG_ADD>(op0, E1, E2, E3); \
    } \
    [[nodiscard]] X64MATCH_V9_ALWAYS_INLINE __m128d NAME##_pd(__m128d op0, __m128d op1, __m128d op2) noexcept { \
        return detail::fma_core_pd<NEG_M1, NEG_ADD>(E1, E2, E3); \
    } \
    [[nodiscard]] X64MATCH_V9_ALWAYS_INLINE __m128d NAME##_sd(__m128d op0, __m128d op1, __m128d op2) noexcept { \
        return detail::fma_core_sd<NEG_M1, NEG_ADD>(op0, E1, E2, E3); \
    } \
    [[nodiscard]] X64MATCH_V9_ALWAYS_INLINE __m256 NAME##256_ps(__m256 op0, __m256 op1, __m256 op2) noexcept { \
        return detail::fma_core256_ps<NEG_M1, NEG_ADD>(E1, E2, E3); \
    } \
    [[nodiscard]] X64MATCH_V9_ALWAYS_INLINE __m256d NAME##256_pd(__m256d op0, __m256d op1, __m256d op2) noexcept { \
        return detail::fma_core256_pd<NEG_M1, NEG_ADD>(E1, E2, E3); \
    }

X64MATCH_V9_DEFINE_FMA3_FORM(fmadd132, false, false, op0, op2, op1)
X64MATCH_V9_DEFINE_FMA3_FORM(fmadd213, false, false, op1, op0, op2)
X64MATCH_V9_DEFINE_FMA3_FORM(fmadd231, false, false, op1, op2, op0)
X64MATCH_V9_DEFINE_FMA3_FORM(fmsub132, false, true, op0, op2, op1)
X64MATCH_V9_DEFINE_FMA3_FORM(fmsub213, false, true, op1, op0, op2)
X64MATCH_V9_DEFINE_FMA3_FORM(fmsub231, false, true, op1, op2, op0)
X64MATCH_V9_DEFINE_FMA3_FORM(fnmadd132, true, false, op0, op2, op1)
X64MATCH_V9_DEFINE_FMA3_FORM(fnmadd213, true, false, op1, op0, op2)
X64MATCH_V9_DEFINE_FMA3_FORM(fnmadd231, true, false, op1, op2, op0)
X64MATCH_V9_DEFINE_FMA3_FORM(fnmsub132, true, true, op0, op2, op1)
X64MATCH_V9_DEFINE_FMA3_FORM(fnmsub213, true, true, op1, op0, op2)
X64MATCH_V9_DEFINE_FMA3_FORM(fnmsub231, true, true, op1, op2, op0)

#undef X64MATCH_V9_DEFINE_FMA3_FORM

[[nodiscard]] X64MATCH_V9_ALWAYS_INLINE __m128 add_ps(__m128 a, __m128 b) noexcept {
    const __m128 res = _mm_add_ps(a, b);
    const __m128 qnan = _mm_castsi128_ps(_mm_set1_epi32(0x00400000));
    return _mm_blendv_ps(res, _mm_or_ps(a, qnan), _mm_cmpunord_ps(a, a));
}

[[nodiscard]] X64MATCH_V9_ALWAYS_INLINE __m128 mul_ps(__m128 a, __m128 b) noexcept {
    const __m128 res = _mm_mul_ps(a, b);
    const __m128 qnan = _mm_castsi128_ps(_mm_set1_epi32(0x00400000));
    return _mm_blendv_ps(res, _mm_or_ps(a, qnan), _mm_cmpunord_ps(a, a));
}

[[nodiscard]] X64MATCH_V9_ALWAYS_INLINE __m128 add_ss(__m128 a, __m128 b) noexcept {
    const __m128 res = _mm_add_ss(a, b);
    const __m128 qnan = _mm_castsi128_ps(_mm_set1_epi32(0x00400000));
    const __m128 fix = _mm_blendv_ps(res, _mm_or_ps(a, qnan), _mm_cmpunord_ss(a, a));
    return _mm_move_ss(a, fix);
}

[[nodiscard]] X64MATCH_V9_ALWAYS_INLINE __m128 mul_ss(__m128 a, __m128 b) noexcept {
    const __m128 res = _mm_mul_ss(a, b);
    const __m128 qnan = _mm_castsi128_ps(_mm_set1_epi32(0x00400000));
    const __m128 fix = _mm_blendv_ps(res, _mm_or_ps(a, qnan), _mm_cmpunord_ss(a, a));
    return _mm_move_ss(a, fix);
}

[[nodiscard]] X64MATCH_V9_ALWAYS_INLINE __m128d add_pd(__m128d a, __m128d b) noexcept {
    const __m128d res = _mm_add_pd(a, b);
    const __m128d qnan = _mm_castsi128_pd(_mm_set1_epi64x(0x0008000000000000LL));
    return _mm_blendv_pd(res, _mm_or_pd(a, qnan), _mm_cmpunord_pd(a, a));
}

[[nodiscard]] X64MATCH_V9_ALWAYS_INLINE __m128d mul_pd(__m128d a, __m128d b) noexcept {
    const __m128d res = _mm_mul_pd(a, b);
    const __m128d qnan = _mm_castsi128_pd(_mm_set1_epi64x(0x0008000000000000LL));
    return _mm_blendv_pd(res, _mm_or_pd(a, qnan), _mm_cmpunord_pd(a, a));
}

[[nodiscard]] X64MATCH_V9_ALWAYS_INLINE __m128d add_sd(__m128d a, __m128d b) noexcept {
    const __m128d res = _mm_add_sd(a, b);
    const __m128d qnan = _mm_castsi128_pd(_mm_set1_epi64x(0x0008000000000000LL));
    const __m128d fix = _mm_blendv_pd(res, _mm_or_pd(a, qnan), _mm_cmpunord_sd(a, a));
    return _mm_move_sd(a, fix);
}

[[nodiscard]] X64MATCH_V9_ALWAYS_INLINE __m128d mul_sd(__m128d a, __m128d b) noexcept {
    const __m128d res = _mm_mul_sd(a, b);
    const __m128d qnan = _mm_castsi128_pd(_mm_set1_epi64x(0x0008000000000000LL));
    const __m128d fix = _mm_blendv_pd(res, _mm_or_pd(a, qnan), _mm_cmpunord_sd(a, a));
    return _mm_move_sd(a, fix);
}

[[nodiscard]] X64MATCH_V9_ALWAYS_INLINE __m256 add256_ps(__m256 a, __m256 b) noexcept {
    const __m256 res = _mm256_add_ps(a, b);
    const __m256 qnan = _mm256_castsi256_ps(_mm256_set1_epi32(0x00400000));
    return _mm256_blendv_ps(res, _mm256_or_ps(a, qnan), _mm256_cmp_ps(a, a, _CMP_UNORD_Q));
}

[[nodiscard]] X64MATCH_V9_ALWAYS_INLINE __m256 mul256_ps(__m256 a, __m256 b) noexcept {
    const __m256 res = _mm256_mul_ps(a, b);
    const __m256 qnan = _mm256_castsi256_ps(_mm256_set1_epi32(0x00400000));
    return _mm256_blendv_ps(res, _mm256_or_ps(a, qnan), _mm256_cmp_ps(a, a, _CMP_UNORD_Q));
}

[[nodiscard]] X64MATCH_V9_ALWAYS_INLINE __m256d add256_pd(__m256d a, __m256d b) noexcept {
    const __m256d res = _mm256_add_pd(a, b);
    const __m256d qnan = _mm256_castsi256_pd(_mm256_set1_epi64x(0x0008000000000000LL));
    return _mm256_blendv_pd(res, _mm256_or_pd(a, qnan), _mm256_cmp_pd(a, a, _CMP_UNORD_Q));
}

[[nodiscard]] X64MATCH_V9_ALWAYS_INLINE __m256d mul256_pd(__m256d a, __m256d b) noexcept {
    const __m256d res = _mm256_mul_pd(a, b);
    const __m256d qnan = _mm256_castsi256_pd(_mm256_set1_epi64x(0x0008000000000000LL));
    return _mm256_blendv_pd(res, _mm256_or_pd(a, qnan), _mm256_cmp_pd(a, a, _CMP_UNORD_Q));
}

}  // namespace x64match::phase5_v9

#endif  // X64MATCH_V9_COMMON_HPP
