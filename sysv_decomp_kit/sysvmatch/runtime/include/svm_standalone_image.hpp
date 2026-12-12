#pragma once
// Standalone guest data image: recreates the original data address space from a `svm_guest_data.bin` bundle
// (written by sysvmatch.extract_guest_data) with ZERO original machine code mapped, then wires the fused
// C++20 corpus (sysvmatch.build_corpus) into it.
//
//   * .text is never mapped executable: the gap below rodata stays no-access except the pages holding inline
//     jump-table slices (read-only), so any escaped guest code pointer faults instead of running guest code.
//   * R_X86_64_RELATIVE slots whose target is a corpus function are rewritten to the native C++20 function
//     (vtables, callback tables, .ctors), so no .text trampolines are needed.
//   * Platform specifics (fixed-address allocation, page protection, import binding, TLS offsets) are supplied
//     by the host through StandalonePlatform.
//
// Header-only, C++20, no OS headers except the optional Win32 diagnostics block at the end.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32) && (defined(__x86_64__) || defined(_M_X64))
#  define SVM_STANDALONE_SYSV __attribute__((sysv_abi))
#else
#  define SVM_STANDALONE_SYSV
#endif

namespace svm::standalone {

// ---- Bundle format (docs/FORMATS.md) ------------------------------------------------------------------------
inline constexpr std::uint32_t kGuestDataVersion = 1u;

struct GuestDataHeader {
    std::uint8_t magic[4];  // "SVGD"
    std::uint32_t version;
    std::uint64_t default_image_base;
    std::uint64_t mapped_size;

    std::uint32_t rodata_va;
    std::uint32_t rodata_size;
    std::uint64_t rodata_file_off;

    std::uint32_t rw_va;
    std::uint32_t rw_filesz;
    std::uint32_t rw_memsz;
    std::uint32_t tls_memsz;
    std::uint64_t rw_file_off;

    std::uint32_t ctors_end_va;
    std::uint32_t ctors_sentinel_va;
    std::uint32_t ctors_count;
    std::uint32_t dtors_list_va;

    std::uint32_t fini_flag_va;
    std::uint32_t main_rva;
    std::uint32_t code_end_va;
    std::uint32_t flags;

    std::uint32_t jt_slice_count;
    std::uint32_t rel_relative_count;
    std::uint32_t rel_r64_count;
    std::uint32_t tls_got_count;

    std::uint64_t jt_table_file_off;
    std::uint64_t jt_data_file_off;
    std::uint64_t rel_relative_file_off;
    std::uint64_t rel_r64_file_off;
    std::uint64_t tls_got_file_off;

    std::uint8_t image_sha256[32];
};
static_assert(sizeof(GuestDataHeader) == 184u);

struct JumpTableSlice { std::uint32_t va, size, data_off, reserved; };
struct RelRelative { std::uint32_t r_off; std::int32_t r_add; };
struct RelR64 { std::uint32_t r_off; std::uint16_t sym_idx, reserved; std::int32_t r_add; };
struct TlsGotSlot { std::uint32_t slot_va; std::int32_t orig_tpoff; };
static_assert(sizeof(JumpTableSlice) == 16u && sizeof(RelRelative) == 8u);
static_assert(sizeof(RelR64) == 12u && sizeof(TlsGotSlot) == 8u);

// ---- Bundle format version 2: any SysV ELF (docs/FORMATS.md, "Guest data bundle, version 2") ----------------
// A list of data regions (every non-executable PT_LOAD), RELATIVE relocations, imports by name, jump-table slices
// that live in executable segments, and the init/fini entry points. Written by sysvmatch.guest_bundle.
inline constexpr std::uint32_t kGuestDataVersionGeneric = 2u;

struct GuestDataHeaderV2 {
    std::uint8_t magic[4];  // "SVGD"
    std::uint32_t version;  // 2
    std::uint64_t default_image_base;
    std::uint64_t mapped_size;
    std::uint32_t region_count;
    std::uint32_t relative_count;
    std::uint32_t import_count;
    std::uint32_t jt_slice_count;
    std::uint32_t init_array_va;
    std::uint32_t init_array_count;
    std::uint32_t fini_array_va;
    std::uint32_t fini_array_count;
    std::uint32_t init_func_va;  // DT_INIT (0: none)
    std::uint32_t fini_func_va;  // DT_FINI
    std::uint32_t code_lo;  // executable range [code_lo, code_hi): never mapped, except jump-table slices
    std::uint32_t code_hi;
    std::uint64_t regions_off;
    std::uint64_t relative_off;
    std::uint64_t imports_off;
    std::uint64_t jt_table_off;
    std::uint64_t jt_data_off;
    std::uint64_t strings_off;
    std::uint8_t image_sha256[32];
};
static_assert(sizeof(GuestDataHeaderV2) == 152u);

inline constexpr std::uint32_t kRegionRead = 1u, kRegionWrite = 2u;
struct DataRegion { std::uint32_t va, filesz, memsz, prot; std::uint64_t file_off; };
inline constexpr std::uint16_t kImportWeak = 1u;
struct ImportSlot { std::uint32_t slot_va, name_off; std::int32_t addend; std::uint16_t type, flags; };
static_assert(sizeof(DataRegion) == 24u && sizeof(ImportSlot) == 16u);

// ---- Corpus dispatch table (emitted by build_corpus, `svm_get_func_table`) ----------------------------------
struct FuncTableEntry {
    std::uint64_t va;
    std::uint32_t size;
    std::uint32_t flags;
    void* fn_ptr;
};
inline constexpr std::uint32_t kFuncNoTextPatch = 1u;  // too small / unsafe to hot-patch in a hybrid image

struct CodeRelocEntry {
    std::uint64_t r_off;
    std::uint64_t target_rva;
};

/// Rewrite RELATIVE slots that point at a corpus function to the native function itself.
/// `sorted_entries` must be sorted by va. Returns the number of slots rewritten.
inline std::size_t remap_code_relocs_direct(std::uint8_t* image_base, std::size_t image_size,
                                            const CodeRelocEntry* relocs, std::size_t reloc_count,
                                            const FuncTableEntry* sorted_entries, std::size_t entry_count) noexcept {
    if (!image_base || !relocs || !sorted_entries || reloc_count == 0u || entry_count == 0u) return 0u;
    const auto* end = sorted_entries + entry_count;
    std::size_t remapped = 0u;
    for (std::size_t i = 0u; i < reloc_count; ++i) {
        const CodeRelocEntry& rel = relocs[i];
        if (rel.r_off + sizeof(std::uint64_t) > image_size) continue;
        const auto* it = std::lower_bound(sorted_entries, end, rel.target_rva,
                                          [](const FuncTableEntry& e, std::uint64_t va) noexcept { return e.va < va; });
        if (it != end && it->va == rel.target_rva && it->fn_ptr != nullptr) {
            const auto fn_addr = reinterpret_cast<std::uint64_t>(it->fn_ptr);
            std::memcpy(image_base + rel.r_off, &fn_addr, sizeof(fn_addr));
            ++remapped;
        }
    }
    return remapped;
}

// ---- Host platform hooks --------------------------------------------------------------------------------------
enum class Prot { NoAccess, ReadOnly, ReadWrite };

struct StandalonePlatform {
    // Reserve+commit [base, base+size) read-write at exactly `base`; return false on failure.
    bool (*alloc_fixed)(std::uint64_t base, std::size_t size) = nullptr;
    void (*free_fixed)(std::uint64_t base, std::size_t size) = nullptr;
    bool (*protect)(std::uint64_t addr, std::size_t size, Prot prot) = nullptr;
    // R_X86_64_64 symbol index (target.json standalone.r64_symbols order) -> host address, or nullptr.
    void* (*resolve_r64)(std::uint32_t sym_idx) = nullptr;
    // Initial-exec TLS: original (negative) tp offset -> value to store in the GOT slot for the host TLS model.
    std::int64_t (*map_tls_tpoff)(std::int64_t orig_tpoff) = nullptr;
    // Fill GLOB_DAT / JUMP_SLOT GOT entries (host import tables); may be nullptr.
    bool (*bind_imports)(std::uint8_t* image_base, std::string* err) = nullptr;
    // Version 2 bundles: imported symbol by name -> host address (nullptr: unresolved; allowed for weak ones).
    void* (*resolve_import)(const char* name, bool weak) = nullptr;
};

struct CtorAudit {
    bool sentinel_ok = false;
    std::size_t total = 0, native_resolved = 0, unresolved = 0;
};

class StandaloneImage {
public:
    explicit StandaloneImage(const StandalonePlatform& pf) : pf_(pf) {}
    StandaloneImage(const StandaloneImage&) = delete;
    StandaloneImage& operator=(const StandaloneImage&) = delete;
    ~StandaloneImage() { unload(); }

    const GuestDataHeader& header() const noexcept { return hdr_; }  // version 1 bundles only
    std::uint32_t version() const noexcept { return version_; }
    std::uint64_t image_base() const noexcept { return base_; }
    std::size_t mapped_size() const noexcept { return size_; }
    std::uint64_t code_end() const noexcept { return code_hi_; }
    std::size_t code_reloc_count() const noexcept { return code_relocs_.size(); }

    void unload() noexcept {
        if (base_ != 0 && pf_.free_fixed) pf_.free_fixed(base_, size_);
        base_ = 0;
        size_ = 0;
        hdr_ = {};
        version_ = 0;
        code_lo_ = code_hi_ = 0;
        init_array_va_ = init_array_count_ = fini_array_va_ = fini_array_count_ = 0;
        init_func_va_ = fini_func_va_ = 0;
        func_table_ = nullptr;
        func_count_ = 0;
        code_relocs_.clear();
        jt_pages_.clear();
        ro_spans_.clear();
    }

    /// Map the bundle at its default image base. `bundle` must stay valid only for the duration of the call.
    bool load(const std::uint8_t* bundle, std::size_t bundle_size, std::string* err) {
        auto fail = [&](const char* m) { if (err) *err = m; return false; };
        unload();
        if (!pf_.alloc_fixed || !pf_.protect) return fail("StandalonePlatform.alloc_fixed/protect not set");
        if (bundle_size >= 8u && std::memcmp(bundle, "SVGD", 4) == 0) {
            std::uint32_t ver = 0;
            std::memcpy(&ver, bundle + 4, sizeof(ver));
            if (ver == kGuestDataVersionGeneric) return load_v2(bundle, bundle_size, err);
        }
        if (bundle_size < sizeof(GuestDataHeader)) return fail("bundle too small");
        std::memcpy(&hdr_, bundle, sizeof(hdr_));
        if (std::memcmp(hdr_.magic, "SVGD", 4) != 0 || hdr_.version != kGuestDataVersion) return fail("bad SVGD magic/version");
        version_ = kGuestDataVersion;
        code_lo_ = 0;
        code_hi_ = hdr_.code_end_va;
        auto span_ok = [&](std::uint64_t off, std::uint64_t len) { return off <= bundle_size && len <= bundle_size - off; };
        if (!span_ok(hdr_.rodata_file_off, hdr_.rodata_size) || !span_ok(hdr_.rw_file_off, hdr_.rw_filesz) ||
            !span_ok(hdr_.jt_table_file_off, std::uint64_t{hdr_.jt_slice_count} * sizeof(JumpTableSlice)) ||
            !span_ok(hdr_.rel_relative_file_off, std::uint64_t{hdr_.rel_relative_count} * sizeof(RelRelative)) ||
            !span_ok(hdr_.rel_r64_file_off, std::uint64_t{hdr_.rel_r64_count} * sizeof(RelR64)) ||
            !span_ok(hdr_.tls_got_file_off, std::uint64_t{hdr_.tls_got_count} * sizeof(TlsGotSlot)))
            return fail("truncated bundle");
        if (std::uint64_t{hdr_.rodata_va} + hdr_.rodata_size > hdr_.rw_va ||
            std::uint64_t{hdr_.rw_va} + hdr_.rw_memsz > hdr_.mapped_size)
            return fail("inconsistent segment layout");

        const std::size_t map_sz = align_up(static_cast<std::size_t>(hdr_.mapped_size), 0x10000u);
        if (!pf_.alloc_fixed(hdr_.default_image_base, map_sz)) return fail("fixed-address allocation failed");
        base_ = hdr_.default_image_base;
        size_ = map_sz;
        auto* img = reinterpret_cast<std::uint8_t*>(base_);
        std::memset(img, 0, map_sz);

        // 1. Inline jump-table slices (data that lives inside .text) - the only bytes below rodata.
        const std::uint64_t ro_first = align_down(hdr_.rodata_va);
        const auto* slices = reinterpret_cast<const JumpTableSlice*>(bundle + hdr_.jt_table_file_off);
        for (std::uint32_t i = 0; i < hdr_.jt_slice_count; ++i) {
            const JumpTableSlice s = slices[i];
            if (std::uint64_t{s.va} + s.size > hdr_.code_end_va || !span_ok(hdr_.jt_data_file_off + s.data_off, s.size))
                return fail("bad jump-table slice");
            std::memcpy(img + s.va, bundle + hdr_.jt_data_file_off + s.data_off, s.size);
            for (std::uint64_t p = align_down(s.va); p < align_up(std::uint64_t{s.va} + s.size) && p < ro_first; p += kPage)
                jt_pages_.push_back(p);
        }
        std::sort(jt_pages_.begin(), jt_pages_.end());
        jt_pages_.erase(std::unique(jt_pages_.begin(), jt_pages_.end()), jt_pages_.end());

        // 2. rodata + RW file image (.bss stays zero).
        std::memcpy(img + hdr_.rodata_va, bundle + hdr_.rodata_file_off, hdr_.rodata_size);
        std::memcpy(img + hdr_.rw_va, bundle + hdr_.rw_file_off, hdr_.rw_filesz);

        // 3. RELATIVE relocations; remember the ones that point into .text for remap_code_relocs_direct().
        const auto* rr = reinterpret_cast<const RelRelative*>(bundle + hdr_.rel_relative_file_off);
        for (std::uint32_t i = 0; i < hdr_.rel_relative_count; ++i) {
            const RelRelative r = rr[i];
            if (std::uint64_t{r.r_off} + 8u > map_sz) return fail("RELATIVE r_off out of bounds");
            const std::int64_t add = r.r_add;
            store_u64(img + r.r_off, static_cast<std::uint64_t>(static_cast<std::int64_t>(base_) + add));
            if (add >= 0x20 && static_cast<std::uint64_t>(add) < hdr_.code_end_va)
                code_relocs_.push_back({r.r_off, static_cast<std::uint64_t>(add)});
        }

        // 4. Absolute (R_X86_64_64) relocations against host symbols.
        const auto* r64 = reinterpret_cast<const RelR64*>(bundle + hdr_.rel_r64_file_off);
        for (std::uint32_t i = 0; i < hdr_.rel_r64_count; ++i) {
            const RelR64 r = r64[i];
            if (std::uint64_t{r.r_off} + 8u > map_sz) return fail("R64 r_off out of bounds");
            void* sym = pf_.resolve_r64 ? pf_.resolve_r64(r.sym_idx) : nullptr;
            if (!sym) return fail("unresolved R_X86_64_64 symbol");
            store_u64(img + r.r_off, static_cast<std::uint64_t>(reinterpret_cast<std::int64_t>(sym) + r.r_add));
        }

        // 5. Imports (GLOB_DAT / PLT GOT) are host-specific.
        if (pf_.bind_imports && !pf_.bind_imports(img, err)) return false;

        // 6. Initial-exec TLS GOT slots -> host TLS model.
        const auto* tls = reinterpret_cast<const TlsGotSlot*>(bundle + hdr_.tls_got_file_off);
        for (std::uint32_t i = 0; i < hdr_.tls_got_count; ++i) {
            const TlsGotSlot s = tls[i];
            if (s.orig_tpoff >= 0 || !pf_.map_tls_tpoff) return fail("unexpected TLS GOT slot");
            store_u64(img + s.slot_va, static_cast<std::uint64_t>(pf_.map_tls_tpoff(s.orig_tpoff)));
        }

        // 7. Protections: no executable page anywhere in the guest image.
        if (!pf_.protect(base_, static_cast<std::size_t>(ro_first), Prot::NoAccess)) return fail("protect(.text gap)");
        for (std::uint64_t p : jt_pages_)
            if (!pf_.protect(base_ + p, kPage, Prot::ReadOnly)) return fail("protect(jump-table page)");
        if (!protect_rodata(Prot::ReadOnly)) return fail("protect(rodata)");
        if (!pf_.protect(base_ + hdr_.rw_va, align_up(std::uint64_t{hdr_.rw_memsz}), Prot::ReadWrite)) return fail("protect(rw)");
        return true;
    }

    /// Rewrite code-pointer relocations to the corpus' native functions. Returns slots rewritten.
    std::size_t attach_func_table(const FuncTableEntry* sorted_entries, std::size_t count) {
        if (base_ == 0) return 0;
        func_table_ = sorted_entries;
        func_count_ = count;
        set_readonly_spans(Prot::ReadWrite);
        const std::size_t n = remap_code_relocs_direct(reinterpret_cast<std::uint8_t*>(base_), size_, code_relocs_.data(),
                                                       code_relocs_.size(), sorted_entries, count);
        set_readonly_spans(Prot::ReadOnly);
        return n;
    }

    /// Code relocations still pointing into the (unmapped) guest code after attach_func_table: each one is a
    /// function the corpus has no body for. Writes up to `cap` guest RVAs to `out`; returns the total.
    std::size_t unresolved_code_relocs(std::uint64_t* out, std::size_t cap) const noexcept {
        std::size_t n = 0;
        for (const CodeRelocEntry& r : code_relocs_) {
            const std::uint64_t v = load_u64(reinterpret_cast<const std::uint8_t*>(base_) + r.r_off);
            if (v >= base_ + code_lo_ && v < base_ + code_hi_) {
                if (n < cap) out[n] = r.target_rva;
                ++n;
            }
        }
        return n;
    }

    /// Version 2: run DT_INIT, then the .init_array in order (after attach_func_table). Fails, running nothing, if
    /// an entry has no native function.
    bool run_init_array(std::string* err) const {
        if (version_ != kGuestDataVersionGeneric) return true;
        Fn init = nullptr;
        if (!entry_fn(init_func_va_, &init, "DT_INIT", err) || !check_array(init_array_va_, init_array_count_, ".init_array", err))
            return false;
        if (init) init();
        const auto* img = reinterpret_cast<const std::uint8_t*>(base_);
        for (std::uint32_t i = 0; i < init_array_count_; ++i)
            if (const std::uint64_t v = load_u64(img + init_array_va_ + 8u * i); v != 0u && v != UINT64_MAX)
                reinterpret_cast<Fn>(v)();
        return true;
    }

    /// Version 2: run the .fini_array in reverse, then DT_FINI. Entries without a native function are skipped.
    void run_fini_array() const {
        if (version_ != kGuestDataVersionGeneric || base_ == 0) return;
        const auto* img = reinterpret_cast<const std::uint8_t*>(base_);
        for (std::uint32_t i = fini_array_count_; i-- > 0;) {
            const std::uint64_t v = load_u64(img + fini_array_va_ + 8u * i);
            if (v != 0u && v != UINT64_MAX && !in_guest_code(v)) reinterpret_cast<Fn>(v)();
        }
        Fn fini = nullptr;
        if (entry_fn(fini_func_va_, &fini, "DT_FINI", nullptr) && fini) fini();
    }

    /// .ctors entries that still point into the (unmapped) guest image cannot run.
    CtorAudit audit_ctors() const noexcept {
        CtorAudit a{};
        if (base_ == 0 || hdr_.ctors_sentinel_va < hdr_.rw_va || hdr_.ctors_end_va <= hdr_.ctors_sentinel_va) return a;
        const auto* img = reinterpret_cast<const std::uint8_t*>(base_);
        a.sentinel_ok = load_u64(img + hdr_.ctors_sentinel_va) == UINT64_MAX;
        for (std::uint64_t p = hdr_.ctors_end_va - 8u; p > hdr_.ctors_sentinel_va; p -= 8u) {
            const std::uint64_t v = load_u64(img + p);
            if (v == 0) continue;
            ++a.total;
            (v >= base_ && v < base_ + size_) ? ++a.unresolved : ++a.native_resolved;
        }
        return a;
    }

    /// Run .ctors in ELF order (from __CTOR_END__ backwards). Fails if any entry is unresolved.
    bool run_ctors(std::string* err) const {
        const CtorAudit a = audit_ctors();
        if (!a.sentinel_ok || a.unresolved != 0) {
            if (err) *err = !a.sentinel_ok ? "bad __CTOR_LIST__ sentinel" :
                                              std::to_string(a.unresolved) + " ctors still point into guest .text";
            return false;
        }
        using Fn = SVM_STANDALONE_SYSV void (*)();
        const auto* img = reinterpret_cast<const std::uint8_t*>(base_);
        for (std::uint64_t p = hdr_.ctors_end_va - 8u; p > hdr_.ctors_sentinel_va; p -= 8u)
            if (const std::uint64_t v = load_u64(img + p)) reinterpret_cast<Fn>(v)();
        return true;
    }

    void run_dtors() const {
        if (base_ == 0 || hdr_.dtors_list_va == 0) return;
        auto* img = reinterpret_cast<std::uint8_t*>(base_);
        if (hdr_.fini_flag_va != 0 && img[hdr_.fini_flag_va] != 0u) return;
        using Fn = SVM_STANDALONE_SYSV void (*)();
        for (std::uint64_t p = hdr_.dtors_list_va;; p += 8u) {
            const std::uint64_t fn = load_u64(img + p);
            if (fn == 0) break;
            if (fn < base_ || fn >= base_ + size_) reinterpret_cast<Fn>(fn)();
        }
        if (hdr_.fini_flag_va != 0) img[hdr_.fini_flag_va] = 1u;
    }

private:
    static constexpr std::uint64_t kPage = 0x1000u;
    static constexpr std::uint64_t align_up(std::uint64_t x, std::uint64_t a = kPage) noexcept { return (x + a - 1u) & ~(a - 1u); }
    static constexpr std::uint64_t align_down(std::uint64_t x, std::uint64_t a = kPage) noexcept { return x & ~(a - 1u); }
    static void store_u64(std::uint8_t* p, std::uint64_t v) noexcept { std::memcpy(p, &v, 8); }
    static std::uint64_t load_u64(const std::uint8_t* p) noexcept { std::uint64_t v; std::memcpy(&v, p, 8); return v; }

    bool protect_rodata(Prot prot) const {
        const std::uint64_t lo = align_down(hdr_.rodata_va);
        const std::uint64_t hi = align_up(std::uint64_t{hdr_.rodata_va} + hdr_.rodata_size);
        return pf_.protect(base_ + lo, static_cast<std::size_t>(hi - lo), prot);
    }

    using Fn = SVM_STANDALONE_SYSV void (*)();

    bool in_guest_code(std::uint64_t v) const noexcept { return v >= base_ + code_lo_ && v < base_ + code_hi_; }

    bool check_array(std::uint32_t va, std::uint32_t count, const char* what, std::string* err) const {
        const auto* img = reinterpret_cast<const std::uint8_t*>(base_);
        for (std::uint32_t i = 0; i < count; ++i)
            if (in_guest_code(load_u64(img + va + 8u * i))) {
                if (err) *err = std::string(what) + " entry " + std::to_string(i) + " still points into guest code";
                return false;
            }
        return true;
    }

    /// Native function for a guest entry-point RVA (0: none) through the attached function table.
    bool entry_fn(std::uint32_t rva, Fn* out, const char* what, std::string* err) const {
        *out = nullptr;
        if (rva == 0) return true;
        const FuncTableEntry* end = func_table_ + func_count_;
        const FuncTableEntry* it = std::lower_bound(func_table_, end, std::uint64_t{rva},
                                                    [](const FuncTableEntry& e, std::uint64_t v) { return e.va < v; });
        if (func_table_ == nullptr || it == end || it->va != rva) {
            if (err) *err = std::string(what) + " has no native function";
            return false;
        }
        *out = reinterpret_cast<Fn>(it->fn_ptr);
        return true;
    }

    void set_readonly_spans(Prot prot) const {
        if (version_ == kGuestDataVersion) {
            (void)protect_rodata(prot);
            return;
        }
        for (const auto& [lo, hi] : ro_spans_) (void)pf_.protect(base_ + lo, static_cast<std::size_t>(hi - lo), prot);
    }

    bool load_v2(const std::uint8_t* bundle, std::size_t bundle_size, std::string* err) {
        auto fail = [&](const std::string& m) { if (err) *err = m; unload(); return false; };
        GuestDataHeaderV2 h{};
        if (bundle_size < sizeof(h)) return fail("bundle too small");
        std::memcpy(&h, bundle, sizeof(h));
        auto span_ok = [&](std::uint64_t off, std::uint64_t len) { return off <= bundle_size && len <= bundle_size - off; };
        if (!span_ok(h.regions_off, std::uint64_t{h.region_count} * sizeof(DataRegion)) ||
            !span_ok(h.relative_off, std::uint64_t{h.relative_count} * sizeof(RelRelative)) ||
            !span_ok(h.imports_off, std::uint64_t{h.import_count} * sizeof(ImportSlot)) ||
            !span_ok(h.jt_table_off, std::uint64_t{h.jt_slice_count} * sizeof(JumpTableSlice)) ||
            h.strings_off > bundle_size || h.code_lo > h.code_hi || h.code_hi > h.mapped_size)
            return fail("truncated or inconsistent bundle");
        version_ = kGuestDataVersionGeneric;
        code_lo_ = h.code_lo;
        code_hi_ = h.code_hi;
        init_array_va_ = h.init_array_va;
        init_array_count_ = h.init_array_count;
        fini_array_va_ = h.fini_array_va;
        fini_array_count_ = h.fini_array_count;
        init_func_va_ = h.init_func_va;
        fini_func_va_ = h.fini_func_va;
        const std::size_t map_sz = align_up(static_cast<std::size_t>(h.mapped_size), 0x10000u);
        if (!pf_.alloc_fixed(h.default_image_base, map_sz)) return fail("fixed-address allocation failed");
        base_ = h.default_image_base;
        size_ = map_sz;
        auto* img = reinterpret_cast<std::uint8_t*>(base_);
        std::memset(img, 0, map_sz);

        // 1. Data regions (file part; the rest of memsz stays zero).
        std::vector<DataRegion> regions(h.region_count);
        if (h.region_count) std::memcpy(regions.data(), bundle + h.regions_off, regions.size() * sizeof(DataRegion));
        for (const DataRegion& r : regions) {
            if (std::uint64_t{r.va} + r.memsz > map_sz || r.filesz > r.memsz || !span_ok(r.file_off, r.filesz))
                return fail("bad data region");
            std::memcpy(img + r.va, bundle + r.file_off, r.filesz);
        }
        // 2. Jump-table slices inside executable segments.
        for (std::uint32_t i = 0; i < h.jt_slice_count; ++i) {
            JumpTableSlice sl{};
            std::memcpy(&sl, bundle + h.jt_table_off + i * sizeof(JumpTableSlice), sizeof(sl));
            if (sl.va < h.code_lo || std::uint64_t{sl.va} + sl.size > h.code_hi || !span_ok(h.jt_data_off + sl.data_off, sl.size))
                return fail("bad jump-table slice");
            std::memcpy(img + sl.va, bundle + h.jt_data_off + sl.data_off, sl.size);
            for (std::uint64_t p = align_down(sl.va); p < align_up(std::uint64_t{sl.va} + sl.size); p += kPage)
                jt_pages_.push_back(p);
        }
        // 3. RELATIVE relocations; those that point into code are remapped by attach_func_table().
        for (std::uint32_t i = 0; i < h.relative_count; ++i) {
            RelRelative r{};
            std::memcpy(&r, bundle + h.relative_off + i * sizeof(RelRelative), sizeof(r));
            if (std::uint64_t{r.r_off} + 8u > map_sz) return fail("RELATIVE r_off out of bounds");
            const auto add = static_cast<std::uint64_t>(static_cast<std::uint32_t>(r.r_add));
            store_u64(img + r.r_off, base_ + add);
            if (add >= h.code_lo && add < h.code_hi) code_relocs_.push_back({r.r_off, add});
        }
        // 4. Imports by name (GOT slots, absolute symbol references).
        for (std::uint32_t i = 0; i < h.import_count; ++i) {
            ImportSlot im{};
            std::memcpy(&im, bundle + h.imports_off + i * sizeof(ImportSlot), sizeof(im));
            if (std::uint64_t{im.slot_va} + 8u > map_sz || h.strings_off + im.name_off >= bundle_size)
                return fail("bad import slot");
            const char* name = reinterpret_cast<const char*>(bundle + h.strings_off + im.name_off);
            const bool weak = (im.flags & kImportWeak) != 0u;
            void* sym = pf_.resolve_import ? pf_.resolve_import(name, weak) : nullptr;
            if (!sym && !weak) return fail(std::string("unresolved import ") + name);
            store_u64(img + im.slot_va, sym ? static_cast<std::uint64_t>(reinterpret_cast<std::int64_t>(sym) + im.addend) : 0u);
        }
        // 5. Protections: nothing executable; code pages stay no-access except jump-table slices.
        if (!pf_.protect(base_, map_sz, Prot::NoAccess)) return fail("protect(image)");
        for (std::uint64_t p : jt_pages_)
            if (!pf_.protect(base_ + p, kPage, Prot::ReadOnly)) return fail("protect(jump-table page)");
        for (int pass = 0; pass < 2; ++pass) {  // read-only regions first, so a page shared with RW data ends up RW
            for (const DataRegion& r : regions) {
                const bool w = (r.prot & kRegionWrite) != 0u;
                if (w != (pass == 1) || r.memsz == 0) continue;
                const std::uint64_t lo = align_down(r.va), hi = align_up(std::uint64_t{r.va} + r.memsz);
                if (!w) ro_spans_.emplace_back(lo, hi);
                if (!pf_.protect(base_ + lo, static_cast<std::size_t>(hi - lo), w ? Prot::ReadWrite : Prot::ReadOnly))
                    return fail("protect(region)");
            }
        }
        return true;
    }

    StandalonePlatform pf_;
    GuestDataHeader hdr_{};
    std::uint32_t version_ = 0;
    std::uint64_t base_ = 0;
    std::size_t size_ = 0;
    std::uint64_t code_lo_ = 0, code_hi_ = 0;
    std::uint32_t init_array_va_ = 0, init_array_count_ = 0, fini_array_va_ = 0, fini_array_count_ = 0;
    std::uint32_t init_func_va_ = 0, fini_func_va_ = 0;
    const FuncTableEntry* func_table_ = nullptr;
    std::size_t func_count_ = 0;
    std::vector<CodeRelocEntry> code_relocs_;
    std::vector<std::uint64_t> jt_pages_;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ro_spans_;
};

}  // namespace svm::standalone

// ---- Optional fault diagnostics ------------------------------------------------------------------------------
// With the guest .text no-access, an escaped guest code pointer (an unremapped relocation, or a function address
// materialized by `lea` that the corpus build did not rewrite) dies with an anonymous access violation, and a
// trap in a build without named faults (SVM_LIFT_FAULT) dies without a guest address. These handlers print the
// faulting address (as a guest RVA when it falls inside the guest image), then the stack words that point into
// the host's own code, as link-time addresses (`native - host_bias`), so a frame that smashed its own return
// address can still be traced. `sysvmatch.symbolize` maps both kinds of address back to functions and shards.
// The handler runs once and then lets the fault take its default course.
//
//   install_fault_reporter(img, host_code_lo, host_code_hi, host_bias)
//
// Define SVM_STANDALONE_DIAGNOSTICS (Linux) or SVM_STANDALONE_WIN32_DIAGNOSTICS (Windows) before including.
#if (defined(SVM_STANDALONE_DIAGNOSTICS) && defined(__linux__)) || \
    (defined(_WIN32) && defined(SVM_STANDALONE_WIN32_DIAGNOSTICS))
#  include <cinttypes>
#  include <cstdio>
namespace svm::standalone::diag {
inline std::uint64_t g_guest_lo = 0, g_guest_hi = 0, g_text_hi = 0;
inline std::uint64_t g_host_lo = 0, g_host_hi = 0, g_host_bias = 0;
inline constexpr int kStackWords = 256;

inline void report(const char* what, std::uint64_t pc, std::uint64_t fault_addr, std::uint64_t sp) {
    std::fprintf(stderr, "[standalone] FATAL: %s at pc 0x%016" PRIx64, what, pc);
    if (pc >= g_guest_lo && pc < g_guest_hi)
        std::fprintf(stderr, " (guest rva 0x%08" PRIx64 "%s)", pc - g_guest_lo, pc - g_guest_lo < g_text_hi ? ", unmapped .text" : "");
    else if (pc >= g_host_lo && pc < g_host_hi)
        std::fprintf(stderr, " (native 0x%016" PRIx64 ")", pc - g_host_bias);
    if (fault_addr) {
        std::fprintf(stderr, ", address 0x%016" PRIx64, fault_addr);
        if (fault_addr >= g_guest_lo && fault_addr < g_guest_hi)
            std::fprintf(stderr, " (guest rva 0x%08" PRIx64 ")", fault_addr - g_guest_lo);
    }
    std::fprintf(stderr, "\n");
    for (int i = 0; sp && i < kStackWords; ++i) {
        std::uint64_t w = 0;
        std::memcpy(&w, reinterpret_cast<const void*>(sp + 8u * static_cast<std::uint64_t>(i)), sizeof(w));
        if (w >= g_host_lo && w < g_host_hi)
            std::fprintf(stderr, "[standalone] stack +0x%03x: native 0x%016" PRIx64 "\n", 8 * i, w - g_host_bias);
    }
    std::fflush(stderr);
}

inline void set_ranges(const StandaloneImage& img, std::uint64_t host_lo, std::uint64_t host_hi, std::uint64_t bias) {
    g_guest_lo = img.image_base();
    g_guest_hi = img.image_base() + img.mapped_size();
    g_text_hi = img.code_end();
    g_host_lo = host_lo;
    g_host_hi = host_hi;
    g_host_bias = bias;
}
}  // namespace svm::standalone::diag
#endif

#if defined(SVM_STANDALONE_DIAGNOSTICS) && defined(__linux__)
#  include <csignal>
#  include <ucontext.h>
namespace svm::standalone {
inline void fault_signal_handler(int sig, siginfo_t* si, void* uc_void) {
    auto* uc = static_cast<ucontext_t*>(uc_void);
#  if defined(__x86_64__)
    const auto pc = static_cast<std::uint64_t>(uc->uc_mcontext.gregs[REG_RIP]);
    const auto sp = static_cast<std::uint64_t>(uc->uc_mcontext.gregs[REG_RSP]);
#  elif defined(__aarch64__)
    const auto pc = static_cast<std::uint64_t>(uc->uc_mcontext.pc);
    const auto sp = static_cast<std::uint64_t>(uc->uc_mcontext.sp);
#  else
    const std::uint64_t pc = 0, sp = 0;
#  endif
    const char* what = sig == SIGSEGV ? "access violation" : sig == SIGBUS ? "bus error"
                     : sig == SIGILL ? "illegal instruction (trap)" : sig == SIGTRAP ? "breakpoint" : "signal";
    const bool has_addr = sig == SIGSEGV || sig == SIGBUS;
    diag::report(what, pc, has_addr ? reinterpret_cast<std::uint64_t>(si->si_addr) : 0u, sp);
}
/// Report the first SIGSEGV/SIGBUS/SIGILL/SIGTRAP, then let it take its default action.
inline bool install_fault_reporter(const StandaloneImage& img, std::uint64_t host_lo, std::uint64_t host_hi,
                                   std::uint64_t host_bias) {
    diag::set_ranges(img, host_lo, host_hi, host_bias);
    static std::uint8_t alt_stack[64 * 1024];
    stack_t ss{};
    ss.ss_sp = alt_stack;
    ss.ss_size = sizeof(alt_stack);
    if (sigaltstack(&ss, nullptr) != 0) return false;
    struct sigaction sa{};
    sa.sa_sigaction = &fault_signal_handler;
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_RESETHAND;
    sigemptyset(&sa.sa_mask);
    for (int sig : {SIGSEGV, SIGBUS, SIGILL, SIGTRAP})
        if (sigaction(sig, &sa, nullptr) != 0) return false;
    return true;
}
}  // namespace svm::standalone
#endif

#if defined(_WIN32) && defined(SVM_STANDALONE_WIN32_DIAGNOSTICS)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
namespace svm::standalone {
inline LONG CALLBACK fault_veh(EXCEPTION_POINTERS* ep) {
    static volatile LONG reported = 0;
    const EXCEPTION_RECORD* er = ep->ExceptionRecord;
    const char* what = nullptr;
    std::uint64_t addr = 0;
    switch (er->ExceptionCode) {
        case EXCEPTION_ACCESS_VIOLATION:
            what = "access violation";
            if (er->NumberParameters >= 2u) addr = static_cast<std::uint64_t>(er->ExceptionInformation[1]);
            break;
        case EXCEPTION_ILLEGAL_INSTRUCTION: what = "illegal instruction (trap)"; break;
        case EXCEPTION_BREAKPOINT: what = "breakpoint"; break;
        default: return EXCEPTION_CONTINUE_SEARCH;
    }
    if (InterlockedExchange(&reported, 1) != 0) return EXCEPTION_CONTINUE_SEARCH;
    diag::report(what, reinterpret_cast<std::uint64_t>(er->ExceptionAddress), addr,
                 static_cast<std::uint64_t>(ep->ContextRecord->Rsp));
    return EXCEPTION_CONTINUE_SEARCH;
}
/// Returns the handler cookie for RemoveVectoredExceptionHandler.
inline void* install_fault_reporter(const StandaloneImage& img, std::uint64_t host_lo, std::uint64_t host_hi,
                                    std::uint64_t host_bias) {
    diag::set_ranges(img, host_lo, host_hi, host_bias);
    return AddVectoredExceptionHandler(1u, &fault_veh);
}
/// Earlier name: reports only execution of unmapped guest .text, without a host range.
inline void* install_guest_text_exec_reporter(const StandaloneImage& img) {
    return install_fault_reporter(img, 0u, 0u, 0u);
}
}  // namespace svm::standalone
#endif
