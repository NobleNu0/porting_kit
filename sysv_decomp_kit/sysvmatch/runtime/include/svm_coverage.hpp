#pragma once
// Function coverage of a corpus run (docs/FORMATS.md, "Live coverage").
//
// Build the corpus with clang's -fsanitize-coverage=func,inline-bool-flag,pc-table and -fno-inline-functions
// (`--coverage` in the corpus builders): every lifted function gets one flag that its entry sets, and the PC
// table records the function's own address for that flag. This header supplies the two module-init callbacks
// the instrumentation calls (define SVM_COVERAGE_IMPLEMENTATION in exactly one translation unit), and
// `write_guest_vas`, which maps each set flag back to the guest functions whose native body it belongs to
// (through the corpus dispatch table) and writes one guest VA per line. `sysvmatch.coverage` merges runs.

#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace svm::coverage {

struct Module {
    const bool* flags_begin = nullptr;
    const bool* flags_end = nullptr;
    const std::uintptr_t* pcs_begin = nullptr;  // (pc, flags) pairs, one per coverage flag
    const std::uintptr_t* pcs_end = nullptr;
};

inline constexpr std::size_t kMaxModules = 64u;
inline Module g_modules[kMaxModules]{};
inline std::size_t g_module_count = 0u;

/// Native entry points whose flag was set. Returns the total; at most `cap` are written to `out`.
inline std::size_t hit_functions(std::uintptr_t* out, std::size_t cap) noexcept {
    std::size_t n = 0u;
    for (std::size_t m = 0u; m < g_module_count; ++m) {
        const Module& mod = g_modules[m];
        if (!mod.flags_begin || !mod.pcs_begin) continue;
        const auto flags = static_cast<std::size_t>(mod.flags_end - mod.flags_begin);
        const auto pcs = static_cast<std::size_t>(mod.pcs_end - mod.pcs_begin) / 2u;
        for (std::size_t i = 0u; i < flags && i < pcs; ++i) {
            const bool is_entry = (mod.pcs_begin[2u * i + 1u] & 1u) != 0u;
            if (mod.flags_begin[i] && is_entry) {
                if (n < cap) out[n] = mod.pcs_begin[2u * i];
                ++n;
            }
        }
    }
    return n;
}

/// Write the guest VA of every executed corpus function to `path`. `Entry` needs `.va` and `.fn_ptr` (the
/// corpus dispatch table's entry type). Returns false if the file could not be written.
template <typename Entry>
bool write_guest_vas(const char* path, const Entry* entries, std::size_t entry_count) {
    std::size_t cap = 1u;
    for (std::size_t m = 0u; m < g_module_count; ++m)
        cap += static_cast<std::size_t>(g_modules[m].flags_end - g_modules[m].flags_begin);
    auto* hits = static_cast<std::uintptr_t*>(std::malloc(cap * sizeof(std::uintptr_t)));
    if (!hits) return false;
    const std::size_t n = hit_functions(hits, cap);
    std::FILE* f = std::fopen(path, "w");
    if (!f) {
        std::free(hits);
        return false;
    }
    std::fprintf(f, "# svm coverage v1\n");
    std::size_t unmapped = 0u;
    for (std::size_t i = 0u; i < n && i < cap; ++i) {
        bool mapped = false;
        for (std::size_t e = 0u; e < entry_count; ++e) {
            if (reinterpret_cast<std::uintptr_t>(entries[e].fn_ptr) == hits[i]) {
                std::fprintf(f, "0x%08" PRIx64 "\n", static_cast<std::uint64_t>(entries[e].va));
                mapped = true;
            }
        }
        if (!mapped) ++unmapped;
    }
    std::fprintf(f, "# unmapped %zu\n", unmapped);
    std::fclose(f);
    std::free(hits);
    return true;
}

}  // namespace svm::coverage

#if defined(SVM_COVERAGE_IMPLEMENTATION)
// Module-init callbacks emitted by -fsanitize-coverage=inline-bool-flag,pc-table. The flags and the PC table of
// one module arrive in two calls, in that order.
extern "C" void __sanitizer_cov_bool_flag_init(bool* start, bool* stop) {
    using namespace svm::coverage;
    if (start == stop || g_module_count >= kMaxModules) return;
    g_modules[g_module_count].flags_begin = start;
    g_modules[g_module_count].flags_end = stop;
    ++g_module_count;
}
extern "C" void __sanitizer_cov_pcs_init(const std::uintptr_t* pcs_beg, const std::uintptr_t* pcs_end) {
    using namespace svm::coverage;
    for (std::size_t m = g_module_count; m-- > 0u;) {
        if (!g_modules[m].pcs_begin) {
            g_modules[m].pcs_begin = pcs_beg;
            g_modules[m].pcs_end = pcs_end;
            return;
        }
    }
}
#endif
