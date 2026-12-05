/*
 * msvc_crt_runtime.cpp — Strong C++20 implementations of MSVC static-local & GDK
 * runtime helpers linked via `port_func_aliases.rsp` from target CRT RVAs.
 */

#include "x64port.hpp"
#include "crt_init_tables.inc"
#include "tls_template.inc"

#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace {

std::mutex              g_init_thread_mtx;
std::condition_variable g_init_thread_cv;

inline int32_t* global_init_epoch_ptr() noexcept {
    if (kPortInitThreadEpochRva == 0u) {
        return nullptr;
    }
    return reinterpret_cast<int32_t*>(__x64m_rva_00000000 + kPortInitThreadEpochRva);
}

inline int32_t* current_thread_epoch_ptr() noexcept {
#if defined(_WIN32) && defined(__x86_64__)
    if (kPortTlsIndexRva == 0u) {
        return nullptr;
    }
    uint8_t** tls_ptrs = nullptr;
    asm("movq %%gs:0x58, %0" : "=r"(tls_ptrs));
    uint32_t tls_idx = 0;
    std::memcpy(&tls_idx, __x64m_rva_00000000 + kPortTlsIndexRva, sizeof(tls_idx));
    if (tls_ptrs && tls_ptrs[tls_idx]) {
        return reinterpret_cast<int32_t*>(tls_ptrs[tls_idx] + kPortInitThreadTlsOffset);
    }
#endif
    return nullptr;
}

} // namespace

extern "C" {

void x64port_crt_init_thread_header(int32_t* pOnce) noexcept {
    if (!pOnce) {
        return;
    }
    std::unique_lock<std::mutex> lock(g_init_thread_mtx);
    for (;;) {
        const int32_t state = *pOnce;
        if (state == 0) {
            *pOnce = -1;
            return;
        }
        if (state == -1) {
            g_init_thread_cv.wait(lock);
            continue;
        }
        if (int32_t* tls_ep = current_thread_epoch_ptr()) {
            if (int32_t* g_ep = global_init_epoch_ptr()) {
                *tls_ep = *g_ep;
            }
        }
        return;
    }
}

void x64port_crt_init_thread_footer(int32_t* pOnce) noexcept {
    {
        std::lock_guard<std::mutex> lock(g_init_thread_mtx);
        int32_t next_epoch = 1;
        if (int32_t* g_ep = global_init_epoch_ptr()) {
            next_epoch = ++(*g_ep);
        }
        if (pOnce) {
            *pOnce = next_epoch;
        }
        if (int32_t* tls_ep = current_thread_epoch_ptr()) {
            *tls_ep = next_epoch;
        }
    }
    g_init_thread_cv.notify_all();
}

int x64port_crt_atexit(void (*fn)(void)) noexcept {
    if (!fn) {
        return -1;
    }
    return std::atexit(fn);
}

int32_t x64port_crt_xgame_runtime_init() noexcept {
    return 0; // S_OK
}

void x64port_crt_xgame_runtime_uninit() noexcept {}

} // extern "C"
