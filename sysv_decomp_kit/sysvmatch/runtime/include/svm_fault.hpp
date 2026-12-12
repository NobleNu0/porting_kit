#pragma once
// Default handler for SVM_LIFT_FAULT in corpus builds (compile lifted code with -DSVM_NAMED_FAULTS).
// Include this header in exactly one translation unit of the host with SVM_FAULT_IMPLEMENTATION defined.
//
//   [svm] lift fault: switch target outside the recovered cases at guest 0x00001234 (value 0x00001300)
//
// `g_svm_fault_hook`, when set, runs first (log, break into a debugger, map the address to a source line);
// if it returns, the process aborts. `sysvmatch.symbolize` turns these lines into function names and shards.

#include <cstdint>

extern "C" {
using SvmFaultHook = void (*)(std::uint32_t kind, std::uint64_t guest_va, std::uint64_t value);
extern SvmFaultHook g_svm_fault_hook;
[[noreturn]] void svm_lift_fault(std::uint32_t kind, std::uint64_t guest_va, std::uint64_t value);
}

namespace svm {
inline const char* fault_kind_name(std::uint32_t kind) noexcept {
    switch (kind) {
        case 1u: return "trap instruction";
        case 2u: return "switch target outside the recovered cases";
        case 3u: return "dynamic stack allocation past the alloca zone";
        case 4u: return "guest function has no C++ body";
        case 5u: return "returned from a no-return call";
        default: return "unknown fault";
    }
}
}  // namespace svm

#if defined(SVM_FAULT_IMPLEMENTATION)
#  include <cinttypes>
#  include <cstdio>
#  include <cstdlib>
extern "C" {
SvmFaultHook g_svm_fault_hook = nullptr;
[[noreturn]] void svm_lift_fault(std::uint32_t kind, std::uint64_t guest_va, std::uint64_t value) {
    if (g_svm_fault_hook) g_svm_fault_hook(kind, guest_va, value);
    std::fprintf(stderr, "[svm] lift fault: %s at guest 0x%08" PRIx64 " (value 0x%08" PRIx64 ")\n",
                 svm::fault_kind_name(kind), guest_va, value);
    std::fflush(stderr);
    std::abort();
}
}
#endif
