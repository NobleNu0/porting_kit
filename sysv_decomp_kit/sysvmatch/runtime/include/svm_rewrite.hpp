#pragma once
// ABI adapters for hand-written (rewritten) bodies.
//
// Lifted callers and the dispatch table see every guest function through the lifter's signature: six integer
// registers, N stack slots and eight vector registers, returning the function's return kind (uint64_t, __m128,
// svm::RetXmm2 or svm::Ret128). A rewrite keeps a natural C++ signature, and SVM_REWRITE generates the adapter:
//
//   #include "svm_rewrite.hpp"
//   static float scale(const float* p, float k, int32_t n) { ... }
//   SVM_REWRITE(00001234, scale)          // defines svm_va_00001234 with the lifted signature
//   SVM_REWRITE_N(00001240, wide, 6)      // the same with 6 stack slots (functions with more than 10 integer args)
//
// Calls out of a rewrite to guest functions use their natural prototype on the bridge symbol (the register
// assignment is the same one the lifted body reads):
//
//   SVM_GUEST_FN(00005678, float, (const Vec3*, float));   // declares __svm_va_00005678
//   float d = SVM_GUEST(00005678)(&v, 2.0f);
//
// Argument kinds follow the SysV classification: integers, enums, bool, pointers and references take the next
// integer register and then a stack slot; float, double and __m128 take the next vector register. Return kinds:
// void and integer-class -> i64 (integers are zero-extended from their width), float/double/__m128 -> xmm
// (upper lanes zero), svm::RetXmm2 -> xmm2, svm::Ret128 -> i128. Guest data: svm::rw::at<T>(rva).

#include <array>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <type_traits>
#include <utility>

#include "svm_runtime.hpp"

namespace svm::rw {

template <typename T>
using bare_t = std::remove_cv_t<std::remove_reference_t<T>>;

template <typename T>
inline constexpr bool is_vector_arg = std::is_floating_point_v<bare_t<T>> || std::is_same_v<bare_t<T>, __m128>;

template <typename T>
inline constexpr bool is_integer_arg = std::is_reference_v<T> || std::is_integral_v<bare_t<T>> ||
                                       std::is_enum_v<bare_t<T>> || std::is_pointer_v<bare_t<T>>;

/// Guest object at an image-relative address.
template <typename T>
[[gnu::always_inline]] inline T& at(std::uint64_t rva) noexcept {
    return *reinterpret_cast<T*>(svm::va(rva));
}

template <typename R>
struct ret_kind {
    static_assert(std::is_void_v<R> || is_integer_arg<R> || is_vector_arg<R> || std::is_same_v<R, svm::RetXmm2> ||
                      std::is_same_v<R, svm::Ret128>,
                  "rewrite return type must be void, integer-class, float, double, __m128, svm::RetXmm2 or svm::Ret128");
    using lifted = std::conditional_t<
        is_vector_arg<R>, __m128,
        std::conditional_t<std::is_same_v<R, svm::RetXmm2>, svm::RetXmm2,
                           std::conditional_t<std::is_same_v<R, svm::Ret128>, svm::Ret128, std::uint64_t>>>;
};

template <typename T>
[[gnu::always_inline]] inline auto to_lifted(T v) noexcept {
    using B = bare_t<T>;
    if constexpr (std::is_same_v<B, float>) {
        return _mm_set_ss(v);
    } else if constexpr (std::is_same_v<B, double>) {
        return _mm_castpd_ps(_mm_set_sd(v));
    } else if constexpr (std::is_same_v<B, __m128> || std::is_same_v<B, svm::RetXmm2> || std::is_same_v<B, svm::Ret128>) {
        return v;
    } else if constexpr (std::is_pointer_v<B>) {
        return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(v));
    } else if constexpr (std::is_enum_v<B>) {
        return static_cast<std::uint64_t>(static_cast<std::make_unsigned_t<std::underlying_type_t<B>>>(v));
    } else if constexpr (std::is_same_v<B, bool>) {
        return static_cast<std::uint64_t>(v ? 1u : 0u);
    } else {
        return static_cast<std::uint64_t>(static_cast<std::make_unsigned_t<B>>(v));
    }
}

template <typename T>
[[gnu::always_inline]] inline T from_gpr(std::uint64_t v) noexcept {
    using B = bare_t<T>;
    if constexpr (std::is_reference_v<T>) {
        return *reinterpret_cast<std::remove_reference_t<T>*>(static_cast<std::uintptr_t>(v));
    } else if constexpr (std::is_pointer_v<B>) {
        return reinterpret_cast<B>(static_cast<std::uintptr_t>(v));
    } else if constexpr (std::is_same_v<B, bool>) {
        return (v & 0xFFu) != 0u;
    } else if constexpr (std::is_enum_v<B>) {
        return static_cast<B>(static_cast<std::underlying_type_t<B>>(v));
    } else {
        return static_cast<B>(v);
    }
}

template <typename T>
[[gnu::always_inline]] inline T from_xmm(__m128 v) noexcept {
    using B = bare_t<T>;
    if constexpr (std::is_same_v<B, float>) {
        return _mm_cvtss_f32(v);
    } else if constexpr (std::is_same_v<B, double>) {
        return _mm_cvtsd_f64(_mm_castps_pd(v));
    } else {
        return v;
    }
}

template <typename... A>
struct Slots {
    static_assert(((is_integer_arg<A> || is_vector_arg<A>) && ...),
                  "rewrite argument types must be integer-class, pointer, reference, float, double or __m128");
    // Integer arguments: register/stack index. Vector arguments: 0x100 | xmm index.
    static constexpr std::array<int, sizeof...(A)> pos = [] {
        std::array<int, sizeof...(A)> p{};
        int g = 0, x = 0;
        std::size_t i = 0;
        ((p[i++] = is_vector_arg<A> ? (0x100 | x++) : g++), ...);
        return p;
    }();
    static constexpr int ints = (0 + ... + (is_vector_arg<A> ? 0 : 1));
    static constexpr int vecs = (0 + ... + (is_vector_arg<A> ? 1 : 0));
};

template <typename F>
struct Adapter;

template <typename R, typename... A>
struct Adapter<R (*)(A...)> {
    using lifted_ret = typename ret_kind<R>::lifted;
    using S = Slots<A...>;
    static_assert(S::vecs <= 8, "more than eight vector arguments are passed on the stack; not supported");

    template <auto Fn, std::size_t NG, std::size_t... I>
    [[gnu::always_inline]] static lifted_ret call(const std::uint64_t (&g)[NG], const __m128 (&x)[8],
                                                  std::index_sequence<I...>) {
        static_assert(S::ints <= static_cast<int>(NG), "too many integer arguments for the stack slots given");
        auto arg = [&](auto idx) -> decltype(auto) {
            constexpr std::size_t k = decltype(idx)::value;
            using T = std::tuple_element_t<k, std::tuple<A...>>;
            if constexpr (is_vector_arg<T>) {
                return from_xmm<T>(x[S::pos[k] & 0xFF]);
            } else {
                return from_gpr<T>(g[S::pos[k]]);
            }
        };
        if constexpr (std::is_void_v<R>) {
            Fn(arg(std::integral_constant<std::size_t, I>{})...);
            return 0u;
        } else {
            return to_lifted<R>(Fn(arg(std::integral_constant<std::size_t, I>{})...));
        }
    }

    template <auto Fn, std::size_t NG>
    [[gnu::always_inline]] static lifted_ret invoke(const std::uint64_t (&g)[NG], const __m128 (&x)[8]) {
        return call<Fn>(g, x, std::index_sequence_for<A...>{});
    }
};

}  // namespace svm::rw

#define SVM_RW_XMM_PARAMS __m128 x0, __m128 x1, __m128 x2, __m128 x3, __m128 x4, __m128 x5, __m128 x6, __m128 x7
#define SVM_RW_GPR_PARAMS uint64_t rdi, uint64_t rsi, uint64_t rdx, uint64_t rcx, uint64_t r8, uint64_t r9
#define SVM_RW_STK_4 uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3
#define SVM_RW_STK_5 SVM_RW_STK_4, uint64_t s4
#define SVM_RW_STK_6 SVM_RW_STK_5, uint64_t s5
#define SVM_RW_STK_7 SVM_RW_STK_6, uint64_t s6
#define SVM_RW_STK_8 SVM_RW_STK_7, uint64_t s7
#define SVM_RW_STK_ARGS_4 s0, s1, s2, s3
#define SVM_RW_STK_ARGS_5 SVM_RW_STK_ARGS_4, s4
#define SVM_RW_STK_ARGS_6 SVM_RW_STK_ARGS_5, s5
#define SVM_RW_STK_ARGS_7 SVM_RW_STK_ARGS_6, s6
#define SVM_RW_STK_ARGS_8 SVM_RW_STK_ARGS_7, s7

/// Body of an adapter whose header is written out (the builders expand SVM_REWRITE lines into this form so
/// their line-based parsers see an ordinary definition; RT comes from the manifest's "proto").
#define SVM_RW_FORWARD(FN, NSTK, RT)                                                                              \
    static_assert(std::is_same_v<RT, ::svm::rw::Adapter<decltype(&FN)>::lifted_ret>,                              \
                  "the return kind declared for " #FN " does not match its signature; fix \"proto\" in the manifest"); \
    const uint64_t g_[] = {rdi, rsi, rdx, rcx, r8, r9, SVM_RW_STK_ARGS_##NSTK};                                    \
    const __m128 x_[8] = {x0, x1, x2, x3, x4, x5, x6, x7};                                                         \
    return ::svm::rw::Adapter<decltype(&FN)>::template invoke<&FN>(g_, x_);

/// Define svm_va_<VAHEX> (8 hex digits, no 0x) as the lifted-signature adapter of FN, with NSTK stack slots (4..8).
#define SVM_REWRITE_N(VAHEX, FN, NSTK)                                                                            \
    extern "C" SVM_SYSV_ABI ::svm::rw::Adapter<decltype(&FN)>::lifted_ret svm_va_##VAHEX(                         \
        SVM_RW_GPR_PARAMS, SVM_RW_STK_##NSTK, SVM_RW_XMM_PARAMS) {                                                 \
        SVM_RW_FORWARD(FN, NSTK, ::svm::rw::Adapter<decltype(&FN)>::lifted_ret)                                    \
    }

#define SVM_REWRITE(VAHEX, FN) SVM_REWRITE_N(VAHEX, FN, 4)

/// Declare the bridge to guest function VAHEX with its natural prototype, e.g. SVM_GUEST_FN(00005678, int, (int*)).
#define SVM_GUEST_FN(VAHEX, RET, PARAMS) extern "C" SVM_SYSV_ABI RET __svm_va_##VAHEX PARAMS
#define SVM_GUEST(VAHEX) __svm_va_##VAHEX
