"""Source of the synthetic SysV ELF the tests build (no third-party binaries)."""

SYNTH_C = r"""
#include <stdint.h>
#define API __attribute__((noinline, visibility("default")))

API uint64_t add_mix(uint64_t a, uint64_t b) { return (a + 3 * b) ^ (a >> 7); }

API int64_t clamp_i(int64_t x, int64_t lo, int64_t hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

API uint32_t popcount_loop(uint64_t v) {
    uint32_t n = 0;
    while (v) { n += (uint32_t)(v & 1u); v >>= 1; }
    return n;
}

API int32_t dispatch(uint32_t op, int32_t a, int32_t b) {
    switch (op) {
        case 0: return a + b;
        case 1: return a - b;
        case 2: return a * b;
        case 3: return a & b;
        case 4: return a | b;
        case 5: return a ^ b;
        case 6: return a << (b & 7);
        default: return -1;
    }
}

API uint64_t sum_array(const uint32_t* p, uint64_t n) {
    uint64_t s = 0;
    for (uint64_t i = 0; i < n && i < 64; ++i) s += p[i];
    return s;
}

API uint64_t caller(uint64_t a, uint64_t b) { return add_mix(a, b) + popcount_loop(a ^ b); }

API double lerp(double a, double b, double t) { return a + (b - a) * t; }

/* Dynamic alloca: the VLA makes the compiler emit `mov rsp, reg`, and the buffer is handed to a callee. */
API uint64_t sum_buf(const uint64_t* p, uint64_t n) {
    uint64_t s = 0;
    for (uint64_t i = 0; i < n; ++i) s += p[i] * (i + 1);
    return s;
}

API uint64_t vla_sum(uint64_t n, uint64_t seed) {
    n = (n & 15) + 1;
    uint64_t buf[n];
    for (uint64_t i = 0; i < n; ++i) buf[i] = seed + i * 3;
    return sum_buf(buf, n) ^ n;
}

/* Fault paths: a trap instruction, and a stack allocation larger than the lifted alloca zone. */
API uint64_t trap_if(uint64_t x) {
    if (x == 42) __builtin_trap();
    return x * 7;
}

API uint64_t stack_hog(uint64_t n) {
    volatile uint8_t buf[n];
    buf[0] = 1;
    buf[n - 1] = 2;
    return buf[0] + buf[n - 1];
}

/* Hand-written control flow the C compiler will not reliably produce (see tests below). */
__asm__(
    ".intel_syntax noprefix\n"
    ".text\n"

    /* jt_tail(edi=op, rsi=obj, rdx=x): a jump-table switch whose arm 2 ends in a virtual tail call.
       The indirect `jmp rax` there loads rax from memory; it is not a second table dispatch. */
    ".globl jt_tail\n"
    ".type jt_tail,@function\n"
    "jt_tail:\n"
    "    .cfi_startproc\n"
    "    cmp edi, 3\n"
    "    ja .Ljt_tail_def\n"
    "    mov eax, edi\n"
    "    lea rcx, [rip + .Ljt_tail_tab]\n"
    "    movsxd rax, dword ptr [rcx + rax*4]\n"
    "    add rax, rcx\n"
    "    jmp rax\n"
    ".Ljt_tail_0:\n"
    "    lea rax, [rdx + 1]\n"
    "    ret\n"
    ".Ljt_tail_1:\n"
    "    lea rax, [rdx + rdx*2]\n"
    "    ret\n"
    ".Ljt_tail_2:\n"
    "    mov rax, qword ptr [rsi]\n"
    "    mov rdi, rdx\n"
    "    mov rax, qword ptr [rax + 16]\n"
    "    jmp rax\n"
    ".Ljt_tail_3:\n"
    "    lea rax, [rdx - 7]\n"
    "    ret\n"
    ".Ljt_tail_def:\n"
    "    xor eax, eax\n"
    "    ret\n"
    "    .cfi_endproc\n"
    ".size jt_tail, .-jt_tail\n"

    /* jt_hoisted(edi=a, esi=b, rdx=x): two switches whose table bases are loaded up front into
       different registers, the way optimizing compilers hoist them. */
    ".globl jt_hoisted\n"
    ".type jt_hoisted,@function\n"
    "jt_hoisted:\n"
    "    .cfi_startproc\n"
    "    lea r8, [rip + .Ljt_h_tab2]\n"
    "    lea r9, [rip + .Ljt_h_tab1]\n"
    "    cmp edi, 2\n"
    "    ja .Ljt_h_def\n"
    "    mov eax, edi\n"
    "    movsxd rax, dword ptr [r9 + rax*4]\n"
    "    add rax, r9\n"
    "    jmp rax\n"
    ".Ljt_h_a0:\n"
    "    add rdx, 11\n"
    "    jmp .Ljt_h_second\n"
    ".Ljt_h_a1:\n"
    "    add rdx, 23\n"
    "    jmp .Ljt_h_second\n"
    ".Ljt_h_a2:\n"
    "    xor rdx, 0x55\n"
    ".Ljt_h_second:\n"
    "    cmp esi, 2\n"
    "    ja .Ljt_h_def\n"
    "    mov eax, esi\n"
    "    movsxd rax, dword ptr [r8 + rax*4]\n"
    "    add rax, r8\n"
    "    jmp rax\n"
    ".Ljt_h_b0:\n"
    "    lea rax, [rdx + rdx]\n"
    "    ret\n"
    ".Ljt_h_b1:\n"
    "    lea rax, [rdx + 5]\n"
    "    ret\n"
    ".Ljt_h_b2:\n"
    "    mov rax, rdx\n"
    "    not rax\n"
    "    ret\n"
    ".Ljt_h_def:\n"
    "    mov rax, -1\n"
    "    ret\n"
    "    .cfi_endproc\n"
    ".size jt_hoisted, .-jt_hoisted\n"

    ".section .rodata\n"
    ".p2align 2\n"
    ".Ljt_tail_tab:\n"
    "    .long .Ljt_tail_0 - .Ljt_tail_tab\n"
    "    .long .Ljt_tail_1 - .Ljt_tail_tab\n"
    "    .long .Ljt_tail_2 - .Ljt_tail_tab\n"
    "    .long .Ljt_tail_3 - .Ljt_tail_tab\n"
    ".Ljt_h_tab1:\n"
    "    .long .Ljt_h_a0 - .Ljt_h_tab1\n"
    "    .long .Ljt_h_a1 - .Ljt_h_tab1\n"
    "    .long .Ljt_h_a2 - .Ljt_h_tab1\n"
    ".Ljt_h_tab2:\n"
    "    .long .Ljt_h_b0 - .Ljt_h_tab2\n"
    "    .long .Ljt_h_b1 - .Ljt_h_tab2\n"
    "    .long .Ljt_h_b2 - .Ljt_h_tab2\n"
    ".text\n"
    ".att_syntax prefix\n"
);
"""


# A second synthetic library for the standalone fusion test: data that points at code (a function-pointer table,
# a GOT entry, a code address built with lea, .init_array), data that points at data, an import through the PLT,
# writable globals, a jump table in .rodata and the fault paths.
FUSE_C = r"""
#include <stdint.h>
#include <string.h>
#define API __attribute__((noinline, visibility("default")))

typedef uint64_t (*binop)(uint64_t, uint64_t);

API uint64_t add_mix(uint64_t a, uint64_t b) { return (a + 3 * b) ^ (a >> 7); }
API uint64_t mul2(uint64_t a, uint64_t b) { return a * b * 2u; }
__attribute__((noinline, used)) static uint64_t sub_x(uint64_t a, uint64_t b) { return a - b + 11u; }

binop const g_ops[3] = { add_mix, mul2, sub_x };
API uint64_t apply_op(uint32_t i, uint64_t a, uint64_t b) { return g_ops[i % 3u](a, b); }

API uint64_t apply_pick(uint32_t i, uint64_t a, uint64_t b) {
    binop volatile f = (i & 1u) ? sub_x : mul2;
    return f(a, b);
}

/* Exported, so the compiler keeps the pointers (RELATIVE relocations to .rodata) instead of a relative table. */
const char* const g_names[3] = { "alpha", "be", "gamma!" };
API uint64_t name_len(uint32_t i) { return strlen(g_names[i % 3u]) * 10u + i; }

/* The volatile read keeps the constructor from being evaluated at compile time. */
static volatile uint64_t g_bias = 3u;
static uint64_t g_seed;
uint64_t g_counter;
__attribute__((constructor)) static void init_seed(void) { g_seed = 0x5eedu + g_bias; }
API uint64_t bump(uint64_t by) { g_counter += by; return g_counter ^ g_seed; }

API int32_t dispatch(uint32_t op, int32_t a, int32_t b) {
    switch (op) {
        case 0: return a + b;
        case 1: return a - b;
        case 2: return a * b;
        case 3: return a & b;
        case 4: return a | b;
        case 5: return a ^ b;
        case 6: return a << (b & 7);
        default: return -1;
    }
}

API double lerp(double a, double b, double t) { return a + (b - a) * t; }

API uint64_t trap_if(uint64_t x) {
    if (x == 42) __builtin_trap();
    return x * 7;
}

API uint64_t poke(uint64_t addr) { *(volatile uint64_t*)addr = 1; return 0; }
"""


# A small "class" for the rewrite tests: an initializer, two methods and a helper only one method calls.
CLASS_C = r"""
#include <stdint.h>
#define API __attribute__((noinline, visibility("default")))

typedef struct { int32_t count; int32_t cap; int64_t total; int64_t* items; } Bag;

__attribute__((noinline, visibility("hidden"))) int64_t bag_clamp(int64_t v) {
    return v < -1000 ? -1000 : (v > 1000 ? 1000 : v);
}

API void bag_init(Bag* b, int64_t* storage, int32_t cap) {
    b->count = 0; b->cap = cap; b->total = 0; b->items = storage;
}

API int32_t bag_push(Bag* b, int64_t v) {
    if (b->count >= b->cap) return 0;
    v = bag_clamp(v);
    b->items[b->count++] = v;
    b->total += v;
    return 1;
}

API int64_t bag_mean(const Bag* b) { return b->count ? b->total / b->count : 0; }

API int64_t unrelated(int64_t a, int64_t b) { return a * 3 - b; }
"""

# The class with a driver that builds a Bag on its own stack: a recorded call carries real object state.
REC_C = CLASS_C + r"""
API int64_t run_bag(int64_t n, int64_t seed, int64_t cap) {
    int64_t storage[64];
    Bag b;
    bag_init(&b, storage, (int32_t)(cap > 64 ? 64 : cap));
    for (int64_t i = 0; i < n; ++i) bag_push(&b, seed * i - 7);
    return bag_mean(&b) * 1000 + b.count;
}
"""

# The same class rewritten as natural C++ behind SVM_REWRITE adapters. {init}, {push}, {mean}: 8-digit hex VAs.
BAG_REWRITE = r"""#include "svm_rewrite.hpp"

namespace {

struct Bag {
    int32_t count;
    int32_t cap;
    int64_t total;
    int64_t* items;
};

int64_t clamp(int64_t v) { return v < -1000 ? -1000 : (v > 1000 ? 1000 : v); }

void bag_init(Bag* b, int64_t* storage, int32_t cap) {
    b->count = 0;
    b->cap = cap;
    b->total = 0;
    b->items = storage;
}

int32_t bag_push(Bag* b, int64_t v) {
    if (b->count >= b->cap) return 0;
    const int64_t c = clamp(v);
    b->items[b->count] = c;
    b->count = b->count + 1;
    b->total = b->total + c;
    return 1;
}

int64_t bag_mean(const Bag* b) { return b->count != 0 ? b->total / b->count : 0; }

}  // namespace

SVM_REWRITE({init}, bag_init)
SVM_REWRITE({push}, bag_push)
SVM_REWRITE({mean}, bag_mean)
"""


# Every lifted return kind, each with direct callers, a tail caller and a caller that reads only part of it.
ABI_C = r"""
#include <stdint.h>
#define API __attribute__((noinline, visibility("default")))

typedef struct { double a, b; } Pair;
typedef struct { uint64_t lo, hi; } U128;

API double scale(double x, double k) { return x * k; }
API double use_scale(double x) { return scale(x, 2.0) + 1.0; }
API double tail_scale(double x) { return scale(x, 3.0); }

API float halve(float x) { return x * 0.5f; }
API double use_halve(double x) { return (double)(halve((float)x) + halve((float)x * 3.0f)); }

API Pair pair_of(double x) { Pair p = { x + 1.0, x * 2.0 }; return p; }
API double pair_sum(double x) { Pair p = pair_of(x); return p.a * 3.0 + p.b; }

API U128 wide_mul(uint64_t a, uint64_t b) {
    unsigned __int128 r = (unsigned __int128)a * b;
    U128 o = { (uint64_t)r, (uint64_t)(r >> 64) };
    return o;
}
API uint64_t wide_hi(uint64_t a, uint64_t b) { return wide_mul(a, b).hi ^ (wide_mul(b, 3).lo << 1); }

API uint64_t plain(uint64_t a) { return a * 5 + 1; }
API uint64_t use_plain(uint64_t a) { return plain(a) + plain(a + 1); }
"""


# A small class hierarchy with RTTI, built with hidden visibility and stripped, so names come only from RTTI,
# vtables and strings.
RTTI_CXX = r"""
#define API extern "C" __attribute__((visibility("default"), noinline))
#define NI __attribute__((noinline))

NI void report(const char* where);

namespace zoo {
struct Animal {
    int legs;
    float weight;
    NI Animal(int l, float w) : legs(l), weight(w) {}
    NI virtual ~Animal() {}
    NI virtual int speak(int x) const { return x + legs; }
    NI virtual float mass() const { return weight; }
};
struct Dog : Animal {
    long tricks;
    NI explicit Dog(long t) : Animal(4, 30.0f), tricks(t) {}
    NI ~Dog() override { report("dog gone"); }
    NI int speak(int x) const override { return x * 2 + static_cast<int>(tricks); }
};
struct Cat final : Animal {
    short lives;
    NI Cat() : Animal(4, 4.5f), lives(9) {}
    NI int speak(int x) const override {
        if (x < 0) report(__PRETTY_FUNCTION__);
        return x - lives;
    }
};
}  // namespace zoo

static volatile int g_reports;
NI void report(const char* where) { g_reports = g_reports + where[0]; }

API int zoo_run(int k) {
    zoo::Animal* a = k ? static_cast<zoo::Animal*>(new zoo::Dog(k)) : static_cast<zoo::Animal*>(new zoo::Cat());
    int r = a->speak(k) + static_cast<int>(a->mass());
    delete a;
    return r;
}
"""


# Exceptions that cross two frames, with a cleanup pad, typed catches (derived, base, int) and a rethrow; and a
# setjmp/longjmp pair.
EH_CXX = r"""
#include <setjmp.h>
#define API extern "C" __attribute__((visibility("default"), noinline))
#define NI __attribute__((noinline))

static volatile int g_cleanups;

struct Error {
    int code;
    NI explicit Error(int c) : code(c) {}
    NI virtual ~Error() { g_cleanups = g_cleanups + 1000; }
    NI virtual int weight() const { return code; }
};
struct BadInput : Error {
    NI explicit BadInput(int c) : Error(c * 10) {}
    NI int weight() const override { return code + 1; }
};
struct Guard {
    NI Guard() { g_cleanups = g_cleanups + 1; }
    NI ~Guard() { g_cleanups = g_cleanups + 10; }
};

NI int parse(int x) {
    if (x < 0) throw BadInput(-x);
    if (x == 0) throw 7;
    if (x == 99) throw Error(5);
    return x * 3;
}
NI int middle(int x) {
    Guard g;
    return parse(x) + 1;
}

API int eh_run(int x) {
    try {
        return middle(x);
    } catch (const BadInput& e) {
        return 1000 + e.weight();
    } catch (const Error& e) {
        return 2000 + e.weight();
    } catch (int v) {
        return 3000 + v;
    }
}
API int eh_rethrow(int x) {
    try {
        try {
            return middle(x);
        } catch (const Error&) {
            g_cleanups = g_cleanups + 100000;
            throw;
        }
    } catch (const Error& e) {
        return 4000 + e.weight();
    }
}
API int eh_cleanups(void) { return g_cleanups; }

static jmp_buf g_jb;
NI void jump_back(int v) { longjmp(g_jb, v); }
API int sj_run(int v) {
    volatile int seen = 0;
    if (int r = setjmp(g_jb)) return r * 100 + seen;
    seen = 7;
    jump_back(v);
    return -1;
}
"""
