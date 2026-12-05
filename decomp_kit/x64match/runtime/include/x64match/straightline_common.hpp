#pragma once
// Win64-MSVC C++20 table-driven & scalar memory helpers for Phase 5 straight-line initializers & registrars.
// Uses __x64m_rva_00000000 for 100% position-independent PE image-base relocation in x64match sandbox / COFF.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

extern "C" uint8_t __x64m_rva_00000000[];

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

[[nodiscard]] inline uint64_t rva_va(uint32_t rva) noexcept {
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(__x64m_rva_00000000 + rva));
}

template <typename T>
[[nodiscard]] inline T read_mem(uint64_t addr) noexcept {
    T v{};
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<uintptr_t>(addr)), sizeof(T));
    return v;
}

template <typename T>
inline void write_mem(uint64_t addr, T val) noexcept {
    std::memcpy(reinterpret_cast<void*>(static_cast<uintptr_t>(addr)), &val, sizeof(T));
}

template <typename T>
[[nodiscard]] inline T read_rva(uint32_t rva) noexcept {
    T v{};
    std::memcpy(&v, __x64m_rva_00000000 + rva, sizeof(T));
    return v;
}

template <typename T>
inline void write_rva(uint32_t rva, T val) noexcept {
    std::memcpy(__x64m_rva_00000000 + rva, &val, sizeof(T));
}

inline void write_rva_ptr(uint32_t dst_rva, uint32_t target_rva) noexcept {
    const uint64_t v = rva_va(target_rva);
    std::memcpy(__x64m_rva_00000000 + dst_rva, &v, sizeof(v));
}

inline void apply_ptrs(const PtrInitEntry* entries, size_t count) noexcept {
    uint8_t* const base = __x64m_rva_00000000;
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(base);
    for (size_t i = 0; i < count; ++i) {
        const uint64_t v = static_cast<uint64_t>(base_addr + entries[i].target_rva);
        std::memcpy(base + entries[i].dst_rva, &v, sizeof(v));
    }
}

inline void apply_u64s(const U64InitEntry* entries, size_t count) noexcept {
    uint8_t* const base = __x64m_rva_00000000;
    for (size_t i = 0; i < count; ++i) {
        std::memcpy(base + entries[i].dst_rva, &entries[i].val, sizeof(uint64_t));
    }
}

inline void apply_u32s(const U32InitEntry* entries, size_t count) noexcept {
    uint8_t* const base = __x64m_rva_00000000;
    for (size_t i = 0; i < count; ++i) {
        std::memcpy(base + entries[i].dst_rva, &entries[i].val, sizeof(uint32_t));
    }
}

inline void apply_u16s(const U16InitEntry* entries, size_t count) noexcept {
    uint8_t* const base = __x64m_rva_00000000;
    for (size_t i = 0; i < count; ++i) {
        std::memcpy(base + entries[i].dst_rva, &entries[i].val, sizeof(uint16_t));
    }
}

inline void apply_u8s(const U8InitEntry* entries, size_t count) noexcept {
    uint8_t* const base = __x64m_rva_00000000;
    for (size_t i = 0; i < count; ++i) {
        base[entries[i].dst_rva] = entries[i].val;
    }
}

inline void apply_zeros(const ZeroRunEntry* entries, size_t count) noexcept {
    uint8_t* const base = __x64m_rva_00000000;
    for (size_t i = 0; i < count; ++i) {
        std::memset(base + entries[i].dst_rva, 0, entries[i].len);
    }
}

}  // namespace x64match::phase5
