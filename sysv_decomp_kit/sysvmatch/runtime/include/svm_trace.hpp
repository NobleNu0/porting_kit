#pragma once
// Recorded inputs (sysvmatch.fuse --record, roadmap 1.7).
//
// A recording build renames each chosen function's body, and the body of each function it calls by name, to
// svm_body_X and defines svm_va_X as a wrapper, so direct calls, `--defsym` calls, the dispatch table and code
// pointers all pass through it. A recorded call appends one JSON line to <dir>/<va>.jsonl when it returns
// (sysv_decomp_kit/docs/FORMATS.md, "Recorded inputs"):
//   {"va", "image_base", "regs" {rdi..r9}, "stack" [...], "xmm" [hex x8], "mem" [{"addr", "hex"}...],
//    "ret" {"kind", ...}, "calls" [callee va...]}
// "mem" holds a bounded snapshot of what each integer argument points to (two levels of pointers), read through
// process_vm_readv so an argument that is not a pointer costs nothing. Native function pointers in arguments and
// snapshots are written as the guest addresses they stand for. <dir> is $SVM_TRACE_DIR, else the build's default;
// $SVM_TRACE_LIMIT caps the records per function (default 256). Linux hosts only.

#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "svm_runtime.hpp"

extern "C" const void* svm_get_func_table(std::size_t* count);

namespace svm::trace {

struct FuncEntry {
    std::uint64_t va;
    std::uint32_t size;
    std::uint32_t flags;
    void* fn_ptr;
};

inline thread_local int g_depth = 0;

struct Frame;
inline thread_local Frame* g_top = nullptr;

// Native function pointer -> guest address (image base + VA), from the dispatch table.
inline const std::unordered_map<std::uint64_t, std::uint64_t>& native_to_guest() {
    static const std::unordered_map<std::uint64_t, std::uint64_t> m = [] {
        std::unordered_map<std::uint64_t, std::uint64_t> out;
        std::size_t n = 0;
        const auto* t = static_cast<const FuncEntry*>(svm_get_func_table(&n));
        for (std::size_t i = 0; i < n; ++i) out.emplace(reinterpret_cast<std::uint64_t>(t[i].fn_ptr), svm::va(t[i].va));
        return out;
    }();
    return m;
}
inline std::uint64_t to_guest(std::uint64_t v) {
    const auto& m = native_to_guest();
    auto it = m.find(v);
    return it == m.end() ? v : it->second;
}

// Copies up to `size` readable bytes at `addr`; returns how many (0: not a readable pointer).
inline std::size_t safe_read(std::uint64_t addr, void* out, std::size_t size) {
    if (addr < 0x10000 || addr >> 47) return 0;
    while (size >= 8) {
        iovec local{out, size}, remote{reinterpret_cast<void*>(addr), size};
        const ssize_t got = process_vm_readv(getpid(), &local, 1, &remote, 1, 0);
        if (got > 0) return static_cast<std::size_t>(got);
        size /= 2;
    }
    return 0;
}

inline void hex(std::string& s, const void* p, std::size_t n) {
    static const char* d = "0123456789abcdef";
    const auto* b = static_cast<const std::uint8_t*>(p);
    for (std::size_t i = 0; i < n; ++i) {
        s += d[b[i] >> 4];
        s += d[b[i] & 15];
    }
}
inline void num(std::string& s, std::uint64_t v) {
    char buf[24];
    std::snprintf(buf, sizeof buf, "\"0x%llx\"", static_cast<unsigned long long>(v));
    s += buf;
}

struct Region {
    std::uint64_t addr;
    std::vector<std::uint8_t> bytes;
};

struct Sink {
    std::mutex mu;
    std::unordered_map<std::uint64_t, int> counts;
    std::string dir;
    int limit = 256;

    explicit Sink(const char* default_dir) {
        const char* d = std::getenv("SVM_TRACE_DIR");
        dir = d && *d ? d : default_dir;
        if (const char* l = std::getenv("SVM_TRACE_LIMIT")) limit = std::atoi(l);
    }
};
inline Sink& sink(const char* default_dir) {
    static Sink s(default_dir);
    return s;
}

struct Frame {
    std::uint64_t va;
    int depth;
    bool recording;
    Frame* parent;
    std::vector<std::uint64_t> calls;
    std::string head;  // "va", "regs", "stack", "xmm", "mem" fields, filled at entry

    Frame(std::uint64_t fva, bool record) : va(fva), depth(++g_depth), recording(record), parent(g_top) {
        if (parent && parent->recording && depth == parent->depth + 1) parent->calls.push_back(fva);
        if (recording) g_top = this;
    }
    ~Frame() {
        if (recording) g_top = parent;
        --g_depth;
    }
    Frame(const Frame&) = delete;
    Frame& operator=(const Frame&) = delete;

    // Entry state: integer and vector arguments, and snapshots of what the integer arguments point to.
    void enter(const std::uint64_t* ints, std::size_t n_ints, const __m128* xmms, std::uint32_t first_size) {
        static const char* kRegs[6] = {"rdi", "rsi", "rdx", "rcx", "r8", "r9"};
        std::string& s = head;
        s += "{\"va\":";
        num(s, va);
        s += ",\"image_base\":";
        num(s, svm::va(0));
        s += ",\"regs\":{";
        for (std::size_t i = 0; i < 6 && i < n_ints; ++i) {
            if (i) s += ",";
            s += "\"";
            s += kRegs[i];
            s += "\":";
            num(s, to_guest(ints[i]));
        }
        s += "},\"stack\":[";
        for (std::size_t i = 6; i < n_ints; ++i) {
            if (i > 6) s += ",";
            num(s, to_guest(ints[i]));
        }
        s += "],\"xmm\":[";
        for (int i = 0; i < 8; ++i) {
            if (i) s += ",";
            s += "\"";
            hex(s, &xmms[i], 16);
            s += "\"";
        }
        s += "],\"mem\":[";
        std::vector<Region> regions;
        std::vector<std::pair<std::uint64_t, std::uint32_t>> work;
        for (std::size_t i = 0; i < n_ints; ++i) work.emplace_back(ints[i], i == 0 && first_size ? first_size : 64u);
        for (int level = 0; level < 2 && !work.empty(); ++level) {
            std::vector<std::pair<std::uint64_t, std::uint32_t>> next;
            for (auto [addr, want] : work) {
                if (regions.size() >= 16) break;
                bool covered = false;
                for (const auto& r : regions)  // overlapping snapshots are fine: the loader merges them
                    if (addr >= r.addr && addr + want <= r.addr + r.bytes.size()) covered = true;
                if (covered) continue;
                Region r{addr, std::vector<std::uint8_t>(want)};
                const std::size_t got = safe_read(addr, r.bytes.data(), want);
                if (!got) continue;
                r.bytes.resize(got);
                for (std::size_t off = 0; off + 8 <= got; off += 8) {
                    std::uint64_t w;
                    std::memcpy(&w, r.bytes.data() + off, 8);
                    const std::uint64_t g = to_guest(w);
                    if (g != w) std::memcpy(r.bytes.data() + off, &g, 8);  // a native function pointer
                    else if (w >= 0x10000 && !(w & 7)) next.emplace_back(w, 64u);
                }
                regions.push_back(std::move(r));
            }
            work.swap(next);
        }
        for (std::size_t i = 0; i < regions.size(); ++i) {
            if (i) s += ",";
            s += "{\"addr\":";
            num(s, regions[i].addr);
            s += ",\"hex\":\"";
            hex(s, regions[i].bytes.data(), regions[i].bytes.size());
            s += "\"}";
        }
        s += "]";
    }

    void finish(const std::string& ret, const char* default_dir) {
        std::string s = head;
        s += ",\"ret\":" + ret + ",\"calls\":[";
        for (std::size_t i = 0; i < calls.size(); ++i) {
            if (i) s += ",";
            num(s, calls[i]);
        }
        s += "]}\n";
        Sink& k = sink(default_dir);
        std::lock_guard<std::mutex> lock(k.mu);
        if (k.counts[va]++ >= k.limit) return;
        char path[4096];
        std::snprintf(path, sizeof path, "%s/%08llx.jsonl", k.dir.c_str(), static_cast<unsigned long long>(va));
        if (std::FILE* f = std::fopen(path, "a")) {
            std::fwrite(s.data(), 1, s.size(), f);
            std::fclose(f);
        }
    }
};

inline std::string ret_i64(std::uint64_t v) {
    std::string s = "{\"kind\":\"i64\",\"rax\":";
    num(s, to_guest(v));
    return s + "}";
}
inline std::string ret_xmm(__m128 v) {
    std::string s = "{\"kind\":\"xmm\",\"xmm0\":\"";
    hex(s, &v, 16);
    return s + "\"}";
}
inline std::string ret_i128(svm::Ret128 v) {
    std::string s = "{\"kind\":\"i128\",\"rax\":";
    num(s, v.rax);
    s += ",\"rdx\":";
    num(s, v.rdx);
    return s + "}";
}
inline std::string ret_xmm2(svm::RetXmm2 v) {
    std::string s = "{\"kind\":\"xmm2\",\"xmm0\":\"";
    hex(s, &v.x0, 8);
    s += "\",\"xmm1\":\"";
    hex(s, &v.x1, 8);
    return s + "\"}";
}

}  // namespace svm::trace
