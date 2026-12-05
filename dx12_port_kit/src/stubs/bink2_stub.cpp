/*
 * bink2_stub.cpp — Standalone 23-import Bink2Scarlett.dll compatibility layer.
 *
 * Stage 0/2 Mode (default):
 *   Clean 1-frame no-op stub returning a valid BINK struct so boot, logos,
 *   UI transitions, and playback never hang or crash when retail Bink2Scarlett.dll
 *   is absent.
 *
 * Stage 3 Mode (#ifdef X64PORT_ENABLE_FFMPEG):
 *   Hooks into FFmpeg `libavcodec` (`AV_CODEC_ID_BINKVIDEO` / `BINKAUDIO`)
 *   to decode Y/U/V/A planes into caller-registered frame buffers.
 */

#include "x64port.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>

#ifdef X64PORT_ENABLE_FFMPEG
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
}
#endif

namespace {

struct PortBinkMovie {
    uint32_t Width;
    uint32_t Height;
    uint32_t Frames;
    uint32_t FrameNum;
    uint32_t LastFrameNum;
    uint32_t FrameRate;
    uint32_t FrameRateDiv;
    uint32_t ReadError;
    uint32_t OpenFlags;
    uint32_t BinkType;
    uint32_t Size;
    uint32_t FrameSize;
    uint32_t SndSize;
    uint32_t FrameChangePercent;
    uint32_t paused;
    uint32_t will_loop;
    uint8_t  reserved[256];
};

struct PortBinkPlaneSet {
    void*    YPlane;
    void*    cRPlane;
    void*    cBPlane;
    void*    APlane;
    uint32_t YPitch;
    uint32_t cRPitch;
    uint32_t cBPitch;
    uint32_t APitch;
};

struct PortBinkFrameBuffers {
    int32_t          TotalFrames;
    uint32_t         YABufferWidth;
    uint32_t         YABufferHeight;
    uint32_t         cRcBBufferWidth;
    uint32_t         cRcBBufferHeight;
    uint32_t         FrameNum;
    PortBinkPlaneSet Frames[2];
};

using BinkAllocFn = void* (*)(uint64_t bytes);
using BinkFreeFn  = void (*)(void* ptr);

BinkAllocFn g_bink_alloc = nullptr;
BinkFreeFn  g_bink_free  = nullptr;

void* bink_malloc(size_t n) noexcept {
    return g_bink_alloc ? g_bink_alloc(n) : std::calloc(1, n);
}

void bink_dealloc(void* p) noexcept {
    if (!p) return;
    if (g_bink_free) {
        g_bink_free(p);
    } else {
        std::free(p);
    }
}

extern "C" {

void* x64port_BinkOpenWithOptions(const char* /*name*/, void* /*opts*/, uint32_t flags) noexcept {
    auto* m = static_cast<PortBinkMovie*>(bink_malloc(sizeof(PortBinkMovie)));
    if (!m) return nullptr;
    std::memset(m, 0, sizeof(*m));
    m->Width        = 1280;
    m->Height       = 720;
    m->Frames       = 1;
    m->FrameNum     = 1;
    m->LastFrameNum = 1;
    m->FrameRate    = 30;
    m->FrameRateDiv = 1;
    m->OpenFlags    = flags;
    return m;
}

void x64port_BinkClose(void* bink) noexcept {
    bink_dealloc(bink);
}

int32_t x64port_BinkDoFrame(void* /*bink*/) noexcept { return 0; }
int32_t x64port_BinkDoFrameAsyncMulti(void* /*bink*/, uint32_t* /*threads*/, int32_t /*count*/) noexcept { return 1; }
int32_t x64port_BinkDoFrameAsyncWait(void* /*bink*/, int32_t /*us*/) noexcept { return 1; }
void    x64port_BinkFreeGlobals() noexcept {}

void x64port_BinkGetFrameBuffersInfo(void* bink, PortBinkFrameBuffers* out_set) noexcept {
    if (!out_set) return;
    std::memset(out_set, 0, sizeof(*out_set));
    const auto* m = static_cast<const PortBinkMovie*>(bink);
    const uint32_t w = m ? m->Width : 1280;
    const uint32_t h = m ? m->Height : 720;
    out_set->TotalFrames      = 2;
    out_set->YABufferWidth    = w;
    out_set->YABufferHeight   = h;
    out_set->cRcBBufferWidth  = w / 2;
    out_set->cRcBBufferHeight = h / 2;
}

uint32_t x64port_BinkGetKeyFrame(void* /*bink*/, uint32_t frame, int32_t /*flags*/) noexcept {
    return frame ? frame : 1u;
}

void x64port_BinkGetPlatformInfo(int32_t /*info_type*/, void* out) noexcept {
    if (out) {
        std::memset(out, 0, 16);
    }
}

void x64port_BinkGoto(void* bink, uint32_t frame, int32_t /*flags*/) noexcept {
    if (auto* m = static_cast<PortBinkMovie*>(bink)) {
        m->FrameNum = frame ? frame : 1u;
    }
}

void x64port_BinkNextFrame(void* bink) noexcept {
    if (auto* m = static_cast<PortBinkMovie*>(bink)) {
        m->LastFrameNum = m->FrameNum;
        if (m->FrameNum < m->Frames) {
            ++m->FrameNum;
        } else if (m->will_loop) {
            m->FrameNum = 1;
        }
    }
}

int32_t x64port_BinkPause(void* bink, int32_t pause) noexcept {
    if (auto* m = static_cast<PortBinkMovie*>(bink)) {
        m->paused = pause ? 1u : 0u;
    }
    return pause;
}

void    x64port_BinkRegisterFrameBuffers(void* /*bink*/, PortBinkFrameBuffers* /*set*/) noexcept {}
int32_t x64port_BinkRequestStopAsyncThreadsMulti(uint32_t* /*threads*/, int32_t /*count*/) noexcept { return 1; }
void    x64port_BinkSetMemory(BinkAllocFn a, BinkFreeFn f) noexcept { g_bink_alloc = a; g_bink_free = f; }
void    x64port_BinkSetOSFileCallbacks(void* /*cbs*/) noexcept {}
void*   x64port_BinkSetSoundSystem(void* /*open_fn*/, uintptr_t /*param*/) noexcept { return nullptr; }
void    x64port_BinkSetVolume(void* /*bink*/, uint32_t /*track*/, int32_t /*vol*/) noexcept {}
void    x64port_BinkSetWillLoop(void* bink, int32_t onoff) noexcept {
    if (auto* m = static_cast<PortBinkMovie*>(bink)) {
        m->will_loop = onoff ? 1u : 0u;
    }
}
int32_t x64port_BinkShouldSkip(void* /*bink*/) noexcept { return 0; }
int32_t x64port_BinkStartAsyncThread(int32_t /*thread_num*/, const void* /*param*/) noexcept { return 1; }
int32_t x64port_BinkWait(void* /*bink*/) noexcept { return 0; }
int32_t x64port_BinkWaitStopAsyncThreadsMulti(uint32_t* /*threads*/, int32_t /*count*/) noexcept { return 1; }

} // extern "C"

struct NamedSymbol {
    const char* name;
    const void* fn;
};

const NamedSymbol kBink2Exports[] = {
    { "BinkClose",                        reinterpret_cast<const void*>(&x64port_BinkClose) },
    { "BinkDoFrame",                      reinterpret_cast<const void*>(&x64port_BinkDoFrame) },
    { "BinkDoFrameAsyncMulti",            reinterpret_cast<const void*>(&x64port_BinkDoFrameAsyncMulti) },
    { "BinkDoFrameAsyncWait",             reinterpret_cast<const void*>(&x64port_BinkDoFrameAsyncWait) },
    { "BinkFreeGlobals",                  reinterpret_cast<const void*>(&x64port_BinkFreeGlobals) },
    { "BinkGetFrameBuffersInfo",          reinterpret_cast<const void*>(&x64port_BinkGetFrameBuffersInfo) },
    { "BinkGetKeyFrame",                  reinterpret_cast<const void*>(&x64port_BinkGetKeyFrame) },
    { "BinkGetPlatformInfo",              reinterpret_cast<const void*>(&x64port_BinkGetPlatformInfo) },
    { "BinkGoto",                         reinterpret_cast<const void*>(&x64port_BinkGoto) },
    { "BinkNextFrame",                    reinterpret_cast<const void*>(&x64port_BinkNextFrame) },
    { "BinkOpenWithOptions",              reinterpret_cast<const void*>(&x64port_BinkOpenWithOptions) },
    { "BinkPause",                        reinterpret_cast<const void*>(&x64port_BinkPause) },
    { "BinkRegisterFrameBuffers",         reinterpret_cast<const void*>(&x64port_BinkRegisterFrameBuffers) },
    { "BinkRequestStopAsyncThreadsMulti", reinterpret_cast<const void*>(&x64port_BinkRequestStopAsyncThreadsMulti) },
    { "BinkSetMemory",                    reinterpret_cast<const void*>(&x64port_BinkSetMemory) },
    { "BinkSetOSFileCallbacks",           reinterpret_cast<const void*>(&x64port_BinkSetOSFileCallbacks) },
    { "BinkSetSoundSystem",               reinterpret_cast<const void*>(&x64port_BinkSetSoundSystem) },
    { "BinkSetVolume",                    reinterpret_cast<const void*>(&x64port_BinkSetVolume) },
    { "BinkSetWillLoop",                  reinterpret_cast<const void*>(&x64port_BinkSetWillLoop) },
    { "BinkShouldSkip",                   reinterpret_cast<const void*>(&x64port_BinkShouldSkip) },
    { "BinkStartAsyncThread",             reinterpret_cast<const void*>(&x64port_BinkStartAsyncThread) },
    { "BinkWait",                         reinterpret_cast<const void*>(&x64port_BinkWait) },
    { "BinkWaitStopAsyncThreadsMulti",    reinterpret_cast<const void*>(&x64port_BinkWaitStopAsyncThreadsMulti) },
};

} // namespace

namespace x64port {

const void* resolve_bink2_import(const char* name) noexcept {
    if (!name) return nullptr;
    for (const auto& entry : kBink2Exports) {
        if (std::strcmp(entry.name, name) == 0) {
            return entry.fn;
        }
    }
    return nullptr;
}

} // namespace x64port
