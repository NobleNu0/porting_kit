#pragma once
// Win64-MSVC C++20 runtime helpers for Phase 5D Unified CFG lifting (cycles + cold-layout DAGs).
// Freestanding-safe (-Wall -Wextra -Wpedantic -Werror), zero local includes, zero inline asm.

#include <cstdint>
#include <immintrin.h>
#include <x64match/dag_common.hpp>

namespace x64match::phase5_cfg {

[[noreturn]] inline void trap_unreachable() noexcept {
    __builtin_trap();
}

inline void cpu_pause() noexcept {
    _mm_pause();
}

[[nodiscard]] inline __m128i maskload_epi32(uint64_t addr, __m128i mask) noexcept {
    return _mm_maskload_epi32(reinterpret_cast<const int*>(static_cast<uintptr_t>(addr)), mask);
}

[[nodiscard]] inline __m256i maskload256_epi32(uint64_t addr, __m256i mask) noexcept {
    return _mm256_maskload_epi32(reinterpret_cast<const int*>(static_cast<uintptr_t>(addr)), mask);
}

inline void maskstore_epi32(uint64_t addr, __m128i mask, __m128i val) noexcept {
    _mm_maskstore_epi32(reinterpret_cast<int*>(static_cast<uintptr_t>(addr)), mask, val);
}

inline void maskstore256_epi32(uint64_t addr, __m256i mask, __m256i val) noexcept {
    _mm256_maskstore_epi32(reinterpret_cast<int*>(static_cast<uintptr_t>(addr)), mask, val);
}

[[nodiscard]] inline __m128i maskload_epi64(uint64_t addr, __m128i mask) noexcept {
    return _mm_maskload_epi64(reinterpret_cast<const long long*>(static_cast<uintptr_t>(addr)), mask);
}

[[nodiscard]] inline __m256i maskload256_epi64(uint64_t addr, __m256i mask) noexcept {
    return _mm256_maskload_epi64(reinterpret_cast<const long long*>(static_cast<uintptr_t>(addr)), mask);
}

inline void maskstore_epi64(uint64_t addr, __m128i mask, __m128i val) noexcept {
    _mm_maskstore_epi64(reinterpret_cast<long long*>(static_cast<uintptr_t>(addr)), mask, val);
}

inline void maskstore256_epi64(uint64_t addr, __m256i mask, __m256i val) noexcept {
    _mm256_maskstore_epi64(reinterpret_cast<long long*>(static_cast<uintptr_t>(addr)), mask, val);
}

[[nodiscard]] inline __m128i maskload_ps(uint64_t addr, __m128i mask) noexcept {
    return _mm_castps_si128(_mm_maskload_ps(reinterpret_cast<const float*>(static_cast<uintptr_t>(addr)), mask));
}

[[nodiscard]] inline __m256i maskload256_ps(uint64_t addr, __m256i mask) noexcept {
    return _mm256_castps_si256(_mm256_maskload_ps(reinterpret_cast<const float*>(static_cast<uintptr_t>(addr)), mask));
}

inline void maskstore_ps(uint64_t addr, __m128i mask, __m128i val) noexcept {
    _mm_maskstore_ps(reinterpret_cast<float*>(static_cast<uintptr_t>(addr)), mask, _mm_castsi128_ps(val));
}

inline void maskstore256_ps(uint64_t addr, __m256i mask, __m256i val) noexcept {
    _mm256_maskstore_ps(reinterpret_cast<float*>(static_cast<uintptr_t>(addr)), mask, _mm256_castsi256_ps(val));
}

[[nodiscard]] inline __m128i maskload_pd(uint64_t addr, __m128i mask) noexcept {
    return _mm_castpd_si128(_mm_maskload_pd(reinterpret_cast<const double*>(static_cast<uintptr_t>(addr)), mask));
}

[[nodiscard]] inline __m256i maskload256_pd(uint64_t addr, __m256i mask) noexcept {
    return _mm256_castpd_si256(_mm256_maskload_pd(reinterpret_cast<const double*>(static_cast<uintptr_t>(addr)), mask));
}

inline void maskstore_pd(uint64_t addr, __m128i mask, __m128i val) noexcept {
    _mm_maskstore_pd(reinterpret_cast<double*>(static_cast<uintptr_t>(addr)), mask, _mm_castsi128_pd(val));
}

inline void maskstore256_pd(uint64_t addr, __m256i mask, __m256i val) noexcept {
    _mm256_maskstore_pd(reinterpret_cast<double*>(static_cast<uintptr_t>(addr)), mask, _mm256_castsi256_pd(val));
}

}  // namespace x64match::phase5_cfg
