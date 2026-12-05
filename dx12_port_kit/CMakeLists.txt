cmake_minimum_required(VERSION 3.25)
project(x64port_dx12 LANGUAGES C CXX ASM)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(X64PORT_LINK_DECOMP "Compile and link decompiled C++20 sources into x64port_native.exe (Windows x64)" ON)
option(X64PORT_ENABLE_FFMPEG "Enable FFmpeg libavcodec Bink2 decoder in bink2_stub.cpp" OFF)
set(X64PORT_DECOMP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../decomp" CACHE PATH "Path to decompiled project tree containing src/win64")
set(X64PORT_GENERATED_DIR "${CMAKE_CURRENT_SOURCE_DIR}/generated" CACHE PATH "Path to gen_link_artifacts.py outputs")
set(X64PORT_RUST_TARGET_DIR "${CMAKE_CURRENT_SOURCE_DIR}/rust/target/release" CACHE PATH "Path to compiled x64port_assets library")

# ---- Platform-independent C++20 prep & stub library ----
add_library(x64port_common STATIC
    src/stubs/bink2_stub.cpp
    src/stubs/bvh_builder_stub.cpp
    src/dx12/dx12_upscaler.cpp
)
target_include_directories(x64port_common PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${X64PORT_GENERATED_DIR}"
)
target_compile_options(x64port_common PRIVATE
    -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra
)
if(X64PORT_ENABLE_FFMPEG)
    target_compile_definitions(x64port_common PRIVATE X64PORT_ENABLE_FFMPEG=1)
endif()

# ---- Host unit test executable (runs on macOS, Linux, and Windows) ----
find_library(X64PORT_ASSETS_LIB
    NAMES x64port_assets libx64port_assets
    PATHS "${X64PORT_RUST_TARGET_DIR}"
    NO_DEFAULT_PATH
)

if(X64PORT_ASSETS_LIB)
    add_executable(x64port_host_tests
        tests/test_host_prep.cpp
    )
    target_link_libraries(x64port_host_tests PRIVATE x64port_common "${X64PORT_ASSETS_LIB}")
    if(WIN32)
        target_link_libraries(x64port_host_tests PRIVATE ws2_32 userenv bcrypt ntdll)
    elseif(APPLE)
        target_link_libraries(x64port_host_tests PRIVATE "-framework Security" "-framework CoreFoundation" dl pthread m)
    else()
        target_link_libraries(x64port_host_tests PRIVATE dl pthread m)
    endif()
    target_compile_options(x64port_host_tests PRIVATE -O2 -Wall -Wextra)
endif()

# ---- Native Windows x64 Executable (`x64port_native.exe`) ----
if(WIN32)
    set(X64PORT_HOST_SOURCES
        src/host/entry.cpp
        src/host/image_loader.cpp
        src/host/msvc_crt_runtime.cpp
        src/host/crt_asm.s
        src/dx12/dx12_device.cpp
        "${X64PORT_GENERATED_DIR}/port_image_section.s"
        "${X64PORT_GENERATED_DIR}/port_trampolines.s"
        "${X64PORT_GENERATED_DIR}/port_oos_stubs.s"
    )

    set(X64PORT_DECOMP_TARGET "")
    if(X64PORT_LINK_DECOMP)
        file(GLOB_RECURSE X64PORT_DECOMP_SOURCES CONFIGURE_DEPENDS
            "${X64PORT_DECOMP_DIR}/src/win64/*.cpp"
        )
        list(LENGTH X64PORT_DECOMP_SOURCES _decomp_count)
        message(STATUS "x64port_native: linking ${_decomp_count} Win64 decomp translation units from ${X64PORT_DECOMP_DIR}")

        # Separate OBJECT library avoids 4 GiB COFF static .lib limit and lets lifted
        # pure-noexcept C++20 TUs compile with -fno-exceptions -fno-rtti while host code keeps STL.
        add_library(x64port_decomp_objs OBJECT ${X64PORT_DECOMP_SOURCES})
        target_include_directories(x64port_decomp_objs PRIVATE "${X64PORT_DECOMP_DIR}/include")
        target_compile_options(x64port_decomp_objs PRIVATE
            -march=x86-64-v3 -maes -mpclmul -mxsave
            -O2 -ffp-contract=off -fno-fast-math
            -fno-exceptions -fno-rtti
            -Wno-unused-parameter -Wno-unused-function -Wno-unused-variable
        )
        set(X64PORT_DECOMP_TARGET "$<TARGET_OBJECTS:x64port_decomp_objs>")
    endif()

    add_executable(x64port_native
        ${X64PORT_HOST_SOURCES}
        ${X64PORT_DECOMP_TARGET}
    )

    target_include_directories(x64port_native PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${X64PORT_GENERATED_DIR}"
        "${X64PORT_DECOMP_DIR}/include"
    )

    # -march=x86-64-v3 + AES/PCLMUL/XSAVE (portable across Intel & AMD CPUs)
    target_compile_options(x64port_native PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-march=x86-64-v3 -maes -mpclmul -mxsave -O2 -ffp-contract=off -fno-fast-math -Wno-unused-parameter>
    )

    target_link_libraries(x64port_native PRIVATE
        x64port_common
        "${X64PORT_ASSETS_LIB}"
        d3d12.lib
        dxgi.lib
        delayimp.lib
        kernel32.lib
        user32.lib
        advapi32.lib
        ws2_32.lib
        winhttp.lib
        bcrypt.lib
        mfplat.lib
        mfreadwrite.lib
        ole32.lib
        userenv.lib
        ntdll.lib
    )

    # Delay-load d3d12.dll so entry.cpp dynamically matches D3D12SDKVersion before load.
    target_link_options(x64port_native PRIVATE
        "-fuse-ld=lld"
        "-Wl,/DELAYLOAD:d3d12.dll"
        "-Wl,/STACK:0x800000"
        "-Wl,/LARGEADDRESSAWARE"
        "-Wl,@${X64PORT_GENERATED_DIR}/port_func_aliases.rsp"
    )
endif()
