#pragma once
// Win64-MSVC C++20 runtime helpers for Phase 5I CFG v5 lifting (lzcnt, vpsadbw).
// Freestanding-safe (-Wall -Wextra -Wpedantic -Werror), zero local includes, zero inline asm.

#include <cstdint>
#include <immintrin.h>
#include <x64match/cfg_common.hpp>

namespace x64match::phase5_v5 {

// Workaround for LLVM 23.1.0 X86 backend over-eager folding of (r & ~0xFFULL) | byte
// into movzbl when rewriting rax from [rax + idx].
[[nodiscard]] inline uint64_t write_lo8(uint64_t reg, uint8_t val) noexcept {
    return reg ^ ((reg ^ static_cast<uint64_t>(val)) & 0xFFULL);
}

[[nodiscard]] inline uint16_t lzcnt16(uint16_t v, x64match::phase5_dag::Flags& fl) noexcept {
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

[[nodiscard]] inline uint32_t lzcnt32(uint32_t v, x64match::phase5_dag::Flags& fl) noexcept {
    const uint32_t res = (v == 0U) ? 32U : static_cast<uint32_t>(__builtin_clz(v));
    fl.cf = static_cast<uint8_t>(v == 0U);
    fl.zf = static_cast<uint8_t>(res == 0U);
    fl.sf = 0U;
    fl.of = 0U;
    fl.pf = 0U;
    return res;
}

[[nodiscard]] inline uint64_t lzcnt64(uint64_t v, x64match::phase5_dag::Flags& fl) noexcept {
    const uint64_t res = (v == 0ULL) ? 64ULL : static_cast<uint64_t>(__builtin_clzll(v));
    fl.cf = static_cast<uint8_t>(v == 0ULL);
    fl.zf = static_cast<uint8_t>(res == 0ULL);
    fl.sf = 0U;
    fl.of = 0U;
    fl.pf = 0U;
    return res;
}

[[nodiscard]] inline __m128i sad_epu8_128(__m128i a, __m128i b) noexcept {
    return _mm_sad_epu8(a, b);
}

[[nodiscard]] inline __m256i sad_epu8_256(__m256i a, __m256i b) noexcept {
    return _mm256_sad_epu8(a, b);
}

// Exact x86-64 hardware FMA3 quiet-NaN propagation (no operand sign flip on vfnmadd* / vfnmsub*).
[[nodiscard]] inline __m128 fnmadd_ps(__m128 a, __m128 b, __m128 c) noexcept {
    const __m128 res = _mm_fnmadd_ps(a, b, c);
    const __m128 qnan = _mm_castsi128_ps(_mm_set1_epi32(0x00400000));
    const __m128 a_q = _mm_or_ps(a, qnan);
    const __m128 b_q = _mm_or_ps(b, qnan);
    const __m128 out_b = _mm_blendv_ps(res, b_q, _mm_cmpunord_ps(b, b));
    return _mm_blendv_ps(out_b, a_q, _mm_cmpunord_ps(a, a));
}

[[nodiscard]] inline __m128 fnmadd_ss(__m128 a, __m128 b, __m128 c) noexcept {
    const __m128 res = _mm_fnmadd_ss(a, b, c);
    const __m128 qnan = _mm_castsi128_ps(_mm_set1_epi32(0x00400000));
    const __m128 a_q = _mm_or_ps(a, qnan);
    const __m128 b_q = _mm_or_ps(b, qnan);
    const __m128 out_b = _mm_blendv_ps(res, b_q, _mm_cmpunord_ss(b, b));
    return _mm_move_ss(res, _mm_blendv_ps(out_b, a_q, _mm_cmpunord_ss(a, a)));
}

[[nodiscard]] inline __m128d fnmadd_pd(__m128d a, __m128d b, __m128d c) noexcept {
    const __m128d res = _mm_fnmadd_pd(a, b, c);
    const __m128d qnan = _mm_castsi128_pd(_mm_set1_epi64x(0x0008000000000000LL));
    const __m128d a_q = _mm_or_pd(a, qnan);
    const __m128d b_q = _mm_or_pd(b, qnan);
    const __m128d out_b = _mm_blendv_pd(res, b_q, _mm_cmpunord_pd(b, b));
    return _mm_blendv_pd(out_b, a_q, _mm_cmpunord_pd(a, a));
}

[[nodiscard]] inline __m128d fnmadd_sd(__m128d a, __m128d b, __m128d c) noexcept {
    const __m128d res = _mm_fnmadd_sd(a, b, c);
    const __m128d qnan = _mm_castsi128_pd(_mm_set1_epi64x(0x0008000000000000LL));
    const __m128d a_q = _mm_or_pd(a, qnan);
    const __m128d b_q = _mm_or_pd(b, qnan);
    const __m128d out_b = _mm_blendv_pd(res, b_q, _mm_cmpunord_sd(b, b));
    return _mm_move_sd(res, _mm_blendv_pd(out_b, a_q, _mm_cmpunord_sd(a, a)));
}

[[nodiscard]] inline __m256 fnmadd256_ps(__m256 a, __m256 b, __m256 c) noexcept {
    const __m256 res = _mm256_fnmadd_ps(a, b, c);
    const __m256 qnan = _mm256_castsi256_ps(_mm256_set1_epi32(0x00400000));
    const __m256 a_q = _mm256_or_ps(a, qnan);
    const __m256 b_q = _mm256_or_ps(b, qnan);
    const __m256 out_b = _mm256_blendv_ps(res, b_q, _mm256_cmp_ps(b, b, _CMP_UNORD_Q));
    return _mm256_blendv_ps(out_b, a_q, _mm256_cmp_ps(a, a, _CMP_UNORD_Q));
}

[[nodiscard]] inline __m256d fnmadd256_pd(__m256d a, __m256d b, __m256d c) noexcept {
    const __m256d res = _mm256_fnmadd_pd(a, b, c);
    const __m256d qnan = _mm256_castsi256_pd(_mm256_set1_epi64x(0x0008000000000000LL));
    const __m256d a_q = _mm256_or_pd(a, qnan);
    const __m256d b_q = _mm256_or_pd(b, qnan);
    const __m256d out_b = _mm256_blendv_pd(res, b_q, _mm256_cmp_pd(b, b, _CMP_UNORD_Q));
    return _mm256_blendv_pd(out_b, a_q, _mm256_cmp_pd(a, a, _CMP_UNORD_Q));
}

[[nodiscard]] inline __m128 fnmsub_ps(__m128 a, __m128 b, __m128 c) noexcept {
    const __m128 res = _mm_fnmsub_ps(a, b, c);
    const __m128 qnan = _mm_castsi128_ps(_mm_set1_epi32(0x00400000));
    const __m128 a_q = _mm_or_ps(a, qnan);
    const __m128 b_q = _mm_or_ps(b, qnan);
    const __m128 out_b = _mm_blendv_ps(res, b_q, _mm_cmpunord_ps(b, b));
    return _mm_blendv_ps(out_b, a_q, _mm_cmpunord_ps(a, a));
}

[[nodiscard]] inline __m128 fnmsub_ss(__m128 a, __m128 b, __m128 c) noexcept {
    const __m128 res = _mm_fnmsub_ss(a, b, c);
    const __m128 qnan = _mm_castsi128_ps(_mm_set1_epi32(0x00400000));
    const __m128 a_q = _mm_or_ps(a, qnan);
    const __m128 b_q = _mm_or_ps(b, qnan);
    const __m128 out_b = _mm_blendv_ps(res, b_q, _mm_cmpunord_ss(b, b));
    return _mm_move_ss(res, _mm_blendv_ps(out_b, a_q, _mm_cmpunord_ss(a, a)));
}

[[nodiscard]] inline __m128d fnmsub_pd(__m128d a, __m128d b, __m128d c) noexcept {
    const __m128d res = _mm_fnmsub_pd(a, b, c);
    const __m128d qnan = _mm_castsi128_pd(_mm_set1_epi64x(0x0008000000000000LL));
    const __m128d a_q = _mm_or_pd(a, qnan);
    const __m128d b_q = _mm_or_pd(b, qnan);
    const __m128d out_b = _mm_blendv_pd(res, b_q, _mm_cmpunord_pd(b, b));
    return _mm_blendv_pd(out_b, a_q, _mm_cmpunord_pd(a, a));
}

[[nodiscard]] inline __m128d fnmsub_sd(__m128d a, __m128d b, __m128d c) noexcept {
    const __m128d res = _mm_fnmsub_sd(a, b, c);
    const __m128d qnan = _mm_castsi128_pd(_mm_set1_epi64x(0x0008000000000000LL));
    const __m128d a_q = _mm_or_pd(a, qnan);
    const __m128d b_q = _mm_or_pd(b, qnan);
    const __m128d out_b = _mm_blendv_pd(res, b_q, _mm_cmpunord_sd(b, b));
    return _mm_move_sd(res, _mm_blendv_pd(out_b, a_q, _mm_cmpunord_sd(a, a)));
}

[[nodiscard]] inline __m256 fnmsub256_ps(__m256 a, __m256 b, __m256 c) noexcept {
    const __m256 res = _mm256_fnmsub_ps(a, b, c);
    const __m256 qnan = _mm256_castsi256_ps(_mm256_set1_epi32(0x00400000));
    const __m256 a_q = _mm256_or_ps(a, qnan);
    const __m256 b_q = _mm256_or_ps(b, qnan);
    const __m256 out_b = _mm256_blendv_ps(res, b_q, _mm256_cmp_ps(b, b, _CMP_UNORD_Q));
    return _mm256_blendv_ps(out_b, a_q, _mm256_cmp_ps(a, a, _CMP_UNORD_Q));
}

[[nodiscard]] inline __m256d fnmsub256_pd(__m256d a, __m256d b, __m256d c) noexcept {
    const __m256d res = _mm256_fnmsub_pd(a, b, c);
    const __m256d qnan = _mm256_castsi256_pd(_mm256_set1_epi64x(0x0008000000000000LL));
    const __m256d a_q = _mm256_or_pd(a, qnan);
    const __m256d b_q = _mm256_or_pd(b, qnan);
    const __m256d out_b = _mm256_blendv_pd(res, b_q, _mm256_cmp_pd(b, b, _CMP_UNORD_Q));
    return _mm256_blendv_pd(out_b, a_q, _mm256_cmp_pd(a, a, _CMP_UNORD_Q));
}

}  // namespace x64match::phase5_v5
