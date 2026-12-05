#pragma once
// Win64-MSVC ABI & PE-address-space helpers for standalone semantic re-implementation.
// Used directly when compiling candidates with `--target=x86_64-pc-windows-msvc -march=znver2`.

#include <cstdint>
#include <cstddef>

namespace x64match::win64 {

// Read the Win64 PE TLS block 0 pointer via gs:[0x58] (ThreadLocalStoragePointer[0]).
inline uint8_t* GetTlsBlock0() noexcept {
#if defined(__x86_64__)
    uint8_t** tls_ptrs = nullptr;
    asm("movq %%gs:0x58, %0" : "=r"(tls_ptrs));
    return tls_ptrs[0];
#else
    return nullptr;
#endif
}

// Read the raw ThreadLocalStoragePointer array VA from gs:[0x58].
inline uint64_t GetTlsPtrArrayVa() noexcept {
#if defined(__x86_64__)
    uint64_t ptr = 0;
    asm("movq %%gs:0x58, %0" : "=r"(ptr));
    return ptr;
#else
    return 0;
#endif
}

template <typename T>
inline T& TlsSlot(size_t byte_offset) noexcept {
    return *reinterpret_cast<T*>(GetTlsBlock0() + byte_offset);
}

// Declare an external PE global or callee symbol bound to its exact RVA at COFF link time.
// In x64match/sandbox/coff.py, any external symbol matching `__x64m_rva_<HEX>` is automatically
// relocated directly to `IMAGE_BASE + 0x<HEX>` inside the single Win64 address space!
#define X64M_EXTERN_GLOBAL(type, name, rva_hex) \
    extern "C" type __x64m_rva_##rva_hex;       \
    static inline type& name = __x64m_rva_##rva_hex

#define X64M_EXTERN_FUNC(ret, name, rva_hex, ...) \
    extern "C" ret __x64m_rva_##rva_hex(__VA_ARGS__); \
    static constexpr auto name = &__x64m_rva_##rva_hex

#define X64M_EXTERN_FUNC_VCALL(ret, name, rva_hex, ...) \
    extern "C" ret __vectorcall __x64m_rva_##rva_hex(__VA_ARGS__); \
    static constexpr auto name = &__x64m_rva_##rva_hex

// Declare an external PE Import Address Table (IAT) pointer slot at RVA `iat_rva_hex`.
// Calls emit `call qword ptr [rip + iat_slot]`, matching target PE IAT calls cleanly and
// mockable via `temp_writes=[(IMAGE_BASE + 0x..., struct.pack('<Q', sb.mock_stub_va(slot)))]`.
#define X64M_EXTERN_IAT(ret, name, iat_rva_hex, ...) \
    extern "C" ret (*__x64m_rva_##iat_rva_hex)(__VA_ARGS__); \
    static inline auto& name = __x64m_rva_##iat_rva_hex

}  // namespace x64match::win64
