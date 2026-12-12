#pragma once
// Guest C++ exceptions on a native host (sysvmatch.eh_tables, roadmap 3.4).
//
// The guest's exception runtime imports are replaced (svm_eh_shim, consulted by the standalone loader before the
// host's own symbols): __cxa_throw throws svm::GuestException, a handle to a header in front of the guest's
// exception object; _Unwind_Resume and __cxa_rethrow throw it again; __cxa_begin_catch / __cxa_end_catch keep a
// per-thread stack of caught exceptions and destroy one when its last handler ends. A lifted call covered by the
// guest's exception table catches the handle and asks svm::eh::land whether this call site's action chain
// matches; type matching walks the guest's own typeinfo objects (exact name, then public bases).
//
// Define SVM_EH_IMPLEMENTATION in exactly one translation unit compiled with -fexceptions (sysvmatch.fuse's
// support unit does). The thrown object is guest memory; its destructor is a lifted function.

#include <cstddef>
#include <cstdint>

extern "C" void* svm_eh_shim(const char* name);

#ifdef SVM_EH_IMPLEMENTATION
#include <dlfcn.h>

#include <cstdlib>
#include <cstring>
#include <exception>
#include <new>

#include "svm_runtime.hpp"

extern "C" void* svm_lookup_func(std::uint64_t va);

namespace svm::eh::detail {

struct Header {
    const void* tinfo = nullptr;
    void* dtor = nullptr;
    void* adjusted = nullptr;  // the object as the matched catch clause sees it (a base subobject)
    Header* next = nullptr;    // caught-exception stack
    int handlers = 0;
    int rethrown = 0;
    std::uint64_t unwind[4] = {};  // what a landing pad receives in rax (stands in for _Unwind_Exception)
};
constexpr std::size_t kHeader = (sizeof(Header) + 15) & ~std::size_t{15};

inline Header* from_obj(void* obj) { return reinterpret_cast<Header*>(static_cast<char*>(obj) - kHeader); }
inline void* obj_of(Header* h) { return reinterpret_cast<char*>(h) + kHeader; }
inline Header* from_unwind(void* u) {
    return reinterpret_cast<Header*>(static_cast<char*>(u) - offsetof(Header, unwind));
}
inline thread_local Header* g_caught = nullptr;

struct Kinds {
    const void* si;
    const void* vmi;
};
// The type_info vtables the loader resolved the guest's typeinfo objects against (address point = symbol + 16).
inline const Kinds& kinds() {
    static const Kinds k = [] {
        auto vt = [](const char* n) -> const void* {
            void* p = dlsym(RTLD_DEFAULT, n);
            return p ? static_cast<const char*>(p) + 16 : nullptr;
        };
        return Kinds{vt("_ZTVN10__cxxabiv120__si_class_type_infoE"), vt("_ZTVN10__cxxabiv121__vmi_class_type_infoE")};
    }();
    return k;
}

template <typename T>
inline T at(const void* p, std::size_t off) {
    T v;
    std::memcpy(&v, static_cast<const char*>(p) + off, sizeof v);
    return v;
}
inline const char* name_of(const void* ti) {
    const char* n = at<const char*>(ti, 8);
    return n && *n == '*' ? n + 1 : n;
}
inline bool same_type(const void* a, const void* b) {
    return a == b || (name_of(a) && name_of(b) && std::strcmp(name_of(a), name_of(b)) == 0);
}

// Is `want` the thrown type `have`, or a public base of it? On success *obj points at that subobject.
inline bool upcast(const void* have, const void* want, void** obj, int depth = 0) {
    if (same_type(have, want)) return true;
    if (depth > 32) return false;
    const void* vptr = at<const void*>(have, 0);
    const Kinds& k = kinds();
    if (vptr && vptr == k.si) return upcast(at<const void*>(have, 16), want, obj, depth + 1);
    if (vptr && vptr == k.vmi) {
        const std::uint32_t count = at<std::uint32_t>(have, 20);
        for (std::uint32_t i = 0; i < count && i < 64; ++i) {
            const void* base = at<const void*>(have, 24 + 16 * i);
            const long flags = at<long>(have, 32 + 16 * i);
            if (!(flags & 2)) continue;  // not a public base
            long off = flags >> 8;
            char* o = static_cast<char*>(*obj);
            if (flags & 1) off = at<long>(at<const char*>(o, 0), static_cast<std::size_t>(off));  // virtual base
            void* sub = o + off;
            if (upcast(base, want, &sub, depth + 1)) {
                *obj = sub;
                return true;
            }
        }
    }
    return false;
}

inline void destroy(Header* h) {
    if (h->dtor) {
        auto p = reinterpret_cast<std::uint64_t>(h->dtor);
#ifdef SVM_FIXED_IMAGE_BASE
        if (p >= SVM_FIXED_IMAGE_BASE)  // a guest address: its lifted body
            if (void* fn = svm_lookup_func(p - SVM_FIXED_IMAGE_BASE)) p = reinterpret_cast<std::uint64_t>(fn);
#endif
        reinterpret_cast<std::uint64_t (*)(std::uint64_t)>(p)(reinterpret_cast<std::uint64_t>(obj_of(h)));
    }
    std::free(h);
}

// The shims, reached only through the pointers svm_eh_shim hands to the loader.
inline void* allocate_exception(std::size_t size) noexcept {
    void* p = std::calloc(1, kHeader + size);
    if (!p) std::abort();
    new (p) Header{};
    return static_cast<char*>(p) + kHeader;
}
inline void free_exception(void* obj) noexcept { std::free(from_obj(obj)); }
[[noreturn]] inline void throw_exception(void* obj, void* tinfo, void* dtor) {
    Header* h = from_obj(obj);
    h->tinfo = tinfo;
    h->dtor = dtor;
    h->adjusted = obj;
    throw ::svm::GuestException{h};
}
[[noreturn]] inline void unwind_resume(void* unwind) { throw ::svm::GuestException{from_unwind(unwind)}; }
inline void* begin_catch(void* unwind) noexcept {
    Header* h = from_unwind(unwind);
    if (h->handlers++ == 0) {
        h->next = g_caught;
        g_caught = h;
    }
    h->rethrown = 0;
    return h->adjusted ? h->adjusted : obj_of(h);
}
inline void end_catch() {
    Header* h = g_caught;
    if (!h || --h->handlers > 0) return;
    g_caught = h->next;
    if (!h->rethrown) destroy(h);
}
[[noreturn]] inline void rethrow() {
    Header* h = g_caught;
    if (!h) std::terminate();
    h->rethrown = 1;
    throw ::svm::GuestException{h};
}
inline void* get_exception_ptr(void* unwind) noexcept {
    Header* h = from_unwind(unwind);
    return h->adjusted ? h->adjusted : obj_of(h);
}

}  // namespace svm::eh::detail

bool svm::eh::land(const GuestException& gx, const Action* acts, unsigned n, std::uint64_t& rax, std::uint64_t& rdx) {
    auto* h = static_cast<detail::Header*>(gx.hdr);
    bool cleanup = false;
    for (unsigned i = 0; i < n; ++i) {
        const Action& a = acts[i];
        if (a.filter > 0) {
            const void* want = nullptr;
            if (a.kind == 1) want = reinterpret_cast<const void*>(svm::va(a.ref));
            if (a.kind == 2) want = detail::at<const void*>(reinterpret_cast<const void*>(svm::va(a.ref)), 0);
            void* obj = detail::obj_of(h);
            if (a.kind == 0 || (want && h->tinfo && detail::upcast(h->tinfo, want, &obj))) {
                h->adjusted = obj;
                rax = reinterpret_cast<std::uint64_t>(h->unwind);
                rdx = static_cast<std::uint32_t>(a.filter);
                return true;
            }
        } else if (a.filter == 0) {
            cleanup = true;
        }
    }
    if (!cleanup) return false;
    rax = reinterpret_cast<std::uint64_t>(h->unwind);
    rdx = 0;
    return true;
}

extern "C" void* svm_eh_shim(const char* name) {
    using namespace svm::eh::detail;
    static const struct { const char* name; void* fn; } kShims[] = {
        {"__cxa_allocate_exception", reinterpret_cast<void*>(&allocate_exception)},
        {"__cxa_free_exception", reinterpret_cast<void*>(&free_exception)},
        {"__cxa_throw", reinterpret_cast<void*>(&throw_exception)},
        {"__cxa_begin_catch", reinterpret_cast<void*>(&begin_catch)},
        {"__cxa_end_catch", reinterpret_cast<void*>(&end_catch)},
        {"__cxa_rethrow", reinterpret_cast<void*>(&rethrow)},
        {"__cxa_get_exception_ptr", reinterpret_cast<void*>(&get_exception_ptr)},
        {"_Unwind_Resume", reinterpret_cast<void*>(&unwind_resume)},
    };
    for (const auto& s : kShims)
        if (std::strcmp(s.name, name) == 0) return s.fn;
    return nullptr;
}
#endif  // SVM_EH_IMPLEMENTATION
