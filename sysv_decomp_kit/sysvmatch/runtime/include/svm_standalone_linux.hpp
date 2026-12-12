#pragma once
// Linux host for a standalone corpus (sysvmatch.fuse objects + a guest data bundle from sysvmatch.guest_bundle).
//
//   svm::standalone::linux_host::Standalone sa;
//   std::string err;
//   if (!sa.start("svm_guest_data.bin", &err)) { ... }   // map data, remap code pointers, run .init_array
//   auto* fn = svm_lookup_func(guest_va);                  // native body of a guest function
//   sa.stop();                                             // .fini_array, DT_FINI
//
// The data image is mapped at the bundle's image base (the corpus was compiled with SVM_FIXED_IMAGE_BASE equal to
// it), with no executable guest page. Imports resolve against the host process (dlsym). The fault reporter prints
// guest RVAs and link-time native addresses for sysvmatch.symbolize.

#include <dlfcn.h>
#include <link.h>
#include <sys/mman.h>

#include <cstdio>
#include <string>
#include <vector>

#define SVM_STANDALONE_DIAGNOSTICS
#include "svm_standalone_image.hpp"

extern "C" const void* svm_get_func_table(std::size_t* count);

namespace svm::standalone::linux_host {

inline bool alloc_fixed(std::uint64_t base, std::size_t size) {
    void* want = reinterpret_cast<void*>(base);
    void* p = mmap(want, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (p == MAP_FAILED) return false;
    if (p != want) {
        munmap(p, size);
        return false;
    }
    return true;
}
inline void free_fixed(std::uint64_t base, std::size_t size) { munmap(reinterpret_cast<void*>(base), size); }
inline bool protect(std::uint64_t addr, std::size_t size, Prot prot) {
    const int p = prot == Prot::NoAccess ? PROT_NONE : prot == Prot::ReadOnly ? PROT_READ : PROT_READ | PROT_WRITE;
    return mprotect(reinterpret_cast<void*>(addr), size, p) == 0;
}
// The guest's C++ exception runtime goes to the corpus's shims (svm_eh.hpp) when it has them.
extern "C" void* svm_eh_shim(const char* name) __attribute__((weak));
inline void* resolve_import(const char* name, bool /*weak*/) {
    if (svm_eh_shim)
        if (void* s = svm_eh_shim(name)) return s;
    return dlsym(RTLD_DEFAULT, name);
}

inline StandalonePlatform platform() {
    StandalonePlatform pf{};
    pf.alloc_fixed = &alloc_fixed;
    pf.free_fixed = &free_fixed;
    pf.protect = &protect;
    pf.resolve_import = &resolve_import;
    return pf;
}

struct ModuleRange { std::uint64_t lo = 0, hi = 0, bias = 0; };

/// Executable range and load bias of the module that contains `addr` (for the fault reporter).
inline ModuleRange module_range(const void* addr) {
    struct Ctx { std::uint64_t a; ModuleRange r; bool found; } ctx{reinterpret_cast<std::uint64_t>(addr), {}, false};
    dl_iterate_phdr([](dl_phdr_info* info, std::size_t, void* data) -> int {
        auto* c = static_cast<Ctx*>(data);
        std::uint64_t lo = ~0ULL, hi = 0;
        for (int i = 0; i < info->dlpi_phnum; ++i) {
            const auto& ph = info->dlpi_phdr[i];
            if (ph.p_type != PT_LOAD || !(ph.p_flags & PF_X)) continue;
            lo = std::min<std::uint64_t>(lo, info->dlpi_addr + ph.p_vaddr);
            hi = std::max<std::uint64_t>(hi, info->dlpi_addr + ph.p_vaddr + ph.p_memsz);
        }
        if (c->a >= lo && c->a < hi) {
            c->r = {lo, hi, info->dlpi_addr};
            c->found = true;
            return 1;
        }
        return 0;
    }, &ctx);
    return ctx.r;
}

inline bool read_file(const char* path, std::vector<std::uint8_t>* out) {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    out->resize(n > 0 ? static_cast<std::size_t>(n) : 0u);
    const bool ok = n > 0 && std::fread(out->data(), 1, out->size(), f) == out->size();
    std::fclose(f);
    return ok;
}

class Standalone {
public:
    Standalone() : img_(platform()) {}

    StandaloneImage& image() noexcept { return img_; }

    /// Map the bundle, point code-pointer relocations at the corpus, install the fault reporter, run DT_INIT and
    /// .init_array.
    bool start(const char* bundle_path, std::string* err, bool run_init = true) {
        std::vector<std::uint8_t> bundle;
        if (!read_file(bundle_path, &bundle)) return fail(err, std::string("cannot read ") + bundle_path);
        if (!img_.load(bundle.data(), bundle.size(), err)) return false;
        std::size_t n = 0;
        const auto* table = static_cast<const FuncTableEntry*>(svm_get_func_table(&n));
        remapped_ = img_.attach_func_table(table, n);
        const ModuleRange host = module_range(reinterpret_cast<const void*>(&svm_get_func_table));
        install_fault_reporter(img_, host.lo, host.hi, host.bias);
        return !run_init || img_.run_init_array(err);
    }

    std::size_t remapped_code_relocs() const noexcept { return remapped_; }

    /// Run .fini_array and DT_FINI (once).
    void stop() {
        if (!stopped_) img_.run_fini_array();
        stopped_ = true;
    }

private:
    static bool fail(std::string* err, const std::string& m) {
        if (err) *err = m;
        return false;
    }
    StandaloneImage img_;
    std::size_t remapped_ = 0;
    bool stopped_ = false;
};

}  // namespace svm::standalone::linux_host
