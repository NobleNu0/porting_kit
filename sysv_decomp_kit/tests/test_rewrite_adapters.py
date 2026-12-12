"""svm_rewrite.hpp: one adapter per argument and return kind, called the way lifted code calls it (roadmap 1.4)."""
from __future__ import annotations

import subprocess

import pytest

import hostbuild as hb
from conftest import needs_linux_x64_clang

pytestmark = needs_linux_x64_clang

REWRITES = r"""
#include "svm_rewrite.hpp"

enum class Mode : int16_t { Add = 1, Mul = -2 };
struct Vec2 { float x, y; };

static uint64_t mix(uint64_t a, int32_t b, uint8_t c) { return a * 3u + static_cast<uint64_t>(b) + c; }
static int32_t neg(int32_t v) { return -v; }
static float scale(const float* p, float k, int32_t n) { float s = 0; for (int32_t i = 0; i < n; ++i) s += p[i]; return s * k; }
static double dot(double a, Vec2* v, double b) { return a * v->x + b * v->y; }
static __m128 add4(__m128 a, __m128 b) { return _mm_add_ps(a, b); }
static bool pick(Mode m, bool flag) { return (m == Mode::Mul) != flag; }
static void store(Vec2& v, float x) { v.x = x; v.y = x * 2.0f; }
static svm::Ret128 split(uint64_t v) { return {v & 0xFFFFFFFFu, v >> 32}; }
static svm::RetXmm2 halves(double a) { return {a / 2.0, a / 4.0}; }
static uint64_t wide(uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t e, uint64_t f, uint64_t g,
                     uint64_t h, uint64_t i, uint64_t j, uint64_t k, uint64_t l) {
    return a + 2 * b + 3 * c + 4 * d + 5 * e + 6 * f + 7 * g + 8 * h + 9 * i + 10 * j + 11 * k + 12 * l;
}

SVM_REWRITE(00000010, mix)
SVM_REWRITE(00000020, neg)
SVM_REWRITE(00000030, scale)
SVM_REWRITE(00000040, dot)
SVM_REWRITE(00000050, add4)
SVM_REWRITE(00000060, pick)
SVM_REWRITE(00000070, store)
SVM_REWRITE(00000080, split)
SVM_REWRITE(00000090, halves)
SVM_REWRITE_N(000000a0, wide, 6)
"""

# The caller sees only lifted signatures, as a lifted body does.
CALLER = r"""
#include <cinttypes>
#include <cstdio>
#include "svm_runtime.hpp"
#define P4 uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t
#define X8 __m128, __m128, __m128, __m128, __m128, __m128, __m128, __m128
extern "C" SVM_SYSV_ABI uint64_t svm_va_00000010(P4, X8);
extern "C" SVM_SYSV_ABI uint64_t svm_va_00000020(P4, X8);
extern "C" SVM_SYSV_ABI __m128 svm_va_00000030(P4, X8);
extern "C" SVM_SYSV_ABI __m128 svm_va_00000040(P4, X8);
extern "C" SVM_SYSV_ABI __m128 svm_va_00000050(P4, X8);
extern "C" SVM_SYSV_ABI uint64_t svm_va_00000060(P4, X8);
extern "C" SVM_SYSV_ABI uint64_t svm_va_00000070(P4, X8);
extern "C" SVM_SYSV_ABI svm::Ret128 svm_va_00000080(P4, X8);
extern "C" SVM_SYSV_ABI svm::RetXmm2 svm_va_00000090(P4, X8);
extern "C" SVM_SYSV_ABI uint64_t svm_va_000000a0(P4, uint64_t, uint64_t, X8);
static __m128 sd(double v) { return _mm_castpd_ps(_mm_set_sd(v)); }
int main() {
    const __m128 z = _mm_setzero_ps();
    float arr[3] = {1.5f, 2.0f, 4.0f};
    struct { float x, y; } v{3.0f, 5.0f};
    std::printf("%" PRIu64 "\n", svm_va_00000010(7, 0xFFFFFFFFFFFFFF00ull | 0xFE, 0x1FF, 0, 0, 0, 0, 0, 0, 0, z, z, z, z, z, z, z, z));
    std::printf("%" PRIx64 "\n", svm_va_00000020(5, 0, 0, 0, 0, 0, 0, 0, 0, 0, z, z, z, z, z, z, z, z));
    std::printf("%.3f\n", _mm_cvtss_f32(svm_va_00000030(reinterpret_cast<uint64_t>(arr), 3, 0, 0, 0, 0, 0, 0, 0, 0,
                                                         _mm_set_ss(2.0f), z, z, z, z, z, z, z)));
    std::printf("%.3f\n", _mm_cvtsd_f64(_mm_castps_pd(svm_va_00000040(reinterpret_cast<uint64_t>(&v), 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                                                    sd(2.0), sd(10.0), z, z, z, z, z, z))));
    float o[4];
    _mm_storeu_ps(o, svm_va_00000050(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, _mm_setr_ps(1, 2, 3, 4), _mm_setr_ps(10, 20, 30, 40), z, z, z, z, z, z));
    std::printf("%.0f %.0f %.0f %.0f\n", o[0], o[1], o[2], o[3]);
    std::printf("%" PRIu64 " %" PRIu64 "\n", svm_va_00000060(0xFFFE, 0x100, 0, 0, 0, 0, 0, 0, 0, 0, z, z, z, z, z, z, z, z),
                svm_va_00000060(1, 1, 0, 0, 0, 0, 0, 0, 0, 0, z, z, z, z, z, z, z, z));
    svm_va_00000070(reinterpret_cast<uint64_t>(&v), 0, 0, 0, 0, 0, 0, 0, 0, 0, _mm_set_ss(1.25f), z, z, z, z, z, z, z);
    std::printf("%.2f %.2f\n", v.x, v.y);
    const svm::Ret128 r = svm_va_00000080(0x1122334455667788ull, 0, 0, 0, 0, 0, 0, 0, 0, 0, z, z, z, z, z, z, z, z);
    std::printf("%" PRIx64 " %" PRIx64 "\n", r.rax, r.rdx);
    const svm::RetXmm2 h = svm_va_00000090(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, sd(10.0), z, z, z, z, z, z, z);
    std::printf("%.2f %.2f\n", h.x0, h.x1);
    std::printf("%" PRIu64 "\n", svm_va_000000a0(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 100, z, z, z, z, z, z, z, z));
    return 0;
}
"""

EXPECTED = [
    str((7 * 3 + (2**64 - 2) + 0xFF) % 2**64),  # b: int32 -2 widens to 2^64-2 and the sum wraps; c: low byte
    "fffffffb",                      # int32 -5, zero-extended from 32 bits
    "15.000",
    "56.000",
    "11 22 33 44",
    "1 1",                           # Mode from the low 16 bits (0xFFFE = Mul), bool from the low byte (0x100 = false)
    "1.25 2.50",
    "55667788 11223344",
    "5.00 2.50",
    str(1 + 2 + 3 + 4 + 5 + 6 + 7 + 8 + 9 + 10 + 11 + 12 * 100),
]


PROTOS = {0x30: "float(const float*, float, int32_t)", 0x40: "double(double, Vec2*, double)",
          0x50: "__m128(__m128, __m128)", 0x80: "svm::Ret128(uint64_t)", 0x90: "svm::RetXmm2(double)"}


@pytest.mark.parametrize("form", ["macro", "expanded"])
def test_adapters_follow_the_sysv_classification(tmp_path, form):
    """`expanded` is what the builders compile: each SVM_REWRITE line written out with its header."""
    from sysvmatch.overrides import expand_rewrites

    src = REWRITES if form == "macro" else expand_rewrites(REWRITES, PROTOS)
    assert (form == "macro") == ("svm_va_00000010(uint64_t rdi" not in src)
    objs = hb.compile_units(tmp_path, {"rewrites": src, "caller": CALLER})
    exe = hb.link(tmp_path, objs)
    run = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
    assert run.stdout.split("\n")[:-1] == EXPECTED


def test_a_wrong_declared_return_kind_is_a_compile_error(tmp_path):
    from sysvmatch.overrides import expand_rewrites
    from sysvmatch.target import RUNTIME_INCLUDE_DIR

    src = tmp_path / "wrong.cpp"
    src.write_text(expand_rewrites('#include "svm_rewrite.hpp"\nstatic float f(int) { return 1; }\nSVM_REWRITE(00000010, f)\n',
                                   {0x10: "int(int)"}), encoding="utf-8")
    res = subprocess.run(["clang++", *hb.HOST_CFLAGS, f"-I{RUNTIME_INCLUDE_DIR}", "-c", str(src), "-o", str(tmp_path / "w.o")],
                         capture_output=True, text=True)
    assert res.returncode != 0 and "return kind declared for f does not match" in res.stderr


def test_unsupported_signature_is_a_compile_error(tmp_path):
    bad = '#include "svm_rewrite.hpp"\nstruct Big { uint64_t a, b, c; };\nstatic Big f(int) { return {}; }\nSVM_REWRITE(00000010, f)\n'
    src = tmp_path / "bad.cpp"
    src.write_text(bad, encoding="utf-8")
    from sysvmatch.target import RUNTIME_INCLUDE_DIR

    res = subprocess.run(["clang++", *hb.HOST_CFLAGS, f"-I{RUNTIME_INCLUDE_DIR}", "-c", str(src), "-o", str(tmp_path / "bad.o")],
                         capture_output=True, text=True)
    assert res.returncode != 0 and "rewrite return type must be" in res.stderr
