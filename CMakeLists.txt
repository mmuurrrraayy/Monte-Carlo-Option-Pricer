cmake_minimum_required(VERSION 3.25)

# Prefer LLD when unversioned ld.lld is installed so Clang static-library
# ThinLTO/IPO works out-of-the-box (including inside CheckIPOSupported).
find_program(_pricer_lld_check NAMES ld.lld lld)
if(_pricer_lld_check AND CMAKE_VERSION VERSION_GREATER_EQUAL "3.29"
   AND NOT DEFINED CMAKE_LINKER_TYPE
   AND NOT CMAKE_EXE_LINKER_FLAGS MATCHES "-fuse-ld=")
    set(CMAKE_LINKER_TYPE LLD)
endif()

project(MonteCarloOptionPricer LANGUAGES CXX)

if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    message(FATAL_ERROR
        "MonteCarloOptionPricer requires Clang (found '${CMAKE_CXX_COMPILER_ID}'). "
        "Configure with -DCMAKE_CXX_COMPILER=clang++ or use a preset from CMakePresets.json.")
endif()

set(CMAKE_CXX_EXTENSIONS OFF)

option(PRICER_USE_CXX26 "Build pricer targets with C++26 instead of C++23" OFF)
option(PRICER_PORTABLE "Build portable binary without -march=native" OFF)
option(PRICER_VEC_REPORT "Emit Clang auto-vectorization reports" OFF)
option(PRICER_ENABLE_SANITIZERS "Enable ASan + UBSan" OFF)
option(PRICER_FAST_TESTS "Use reduced multi-step MC path counts for fast Debug/Sanitizer runs" OFF)
option(PRICER_USE_GOOGLE_BENCHMARK "Fetch Google Benchmark v1.9.1" OFF)

set(PRICER_PGO_MODE "OFF" CACHE STRING "Clang PGO mode: OFF, GENERATE, or USE")
set_property(CACHE PRICER_PGO_MODE PROPERTY STRINGS OFF GENERATE USE)
set(PRICER_PGO_DIR "${CMAKE_SOURCE_DIR}/build-pgo-data" CACHE PATH "Shared directory for Clang PGO profile data")

if(NOT PRICER_PGO_MODE MATCHES "^(OFF|GENERATE|USE)$")
    message(FATAL_ERROR "PRICER_PGO_MODE must be OFF, GENERATE, or USE (got '${PRICER_PGO_MODE}')")
endif()

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    if(PRICER_ENABLE_SANITIZERS)
        set(CMAKE_BUILD_TYPE Debug CACHE STRING
            "Build type (Debug, Release, RelWithDebInfo, MinSizeRel)" FORCE)
    else()
        set(CMAKE_BUILD_TYPE Release CACHE STRING
            "Build type (Debug, Release, RelWithDebInfo, MinSizeRel)" FORCE)
    endif()
endif()

if(PRICER_ENABLE_SANITIZERS AND NOT PRICER_PGO_MODE STREQUAL "OFF")
    message(FATAL_ERROR "PRICER_PGO_MODE cannot be combined with PRICER_ENABLE_SANITIZERS")
endif()

find_package(Threads REQUIRED)
include(CheckIPOSupported)

string(REGEX MATCH "^[0-9]+" _pricer_clang_major "${CMAKE_CXX_COMPILER_VERSION}")

# Fallback LLD flag for CMake < 3.29 where CMAKE_LINKER_TYPE is unavailable.
if(CMAKE_VERSION VERSION_LESS "3.29")
    set(_pricer_lld_flag "")
    find_program(_pricer_lld_versioned NAMES "ld.lld-${_pricer_clang_major}" "lld-${_pricer_clang_major}")
    find_program(_pricer_lld_generic NAMES ld.lld lld)
    if(_pricer_lld_versioned)
        set(_pricer_lld_flag "-fuse-ld=lld-${_pricer_clang_major}")
    elseif(_pricer_lld_generic)
        set(_pricer_lld_flag "-fuse-ld=lld")
    endif()
    if(_pricer_lld_flag)
        if(NOT CMAKE_EXE_LINKER_FLAGS MATCHES "-fuse-ld=")
            set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${_pricer_lld_flag}" CACHE STRING "" FORCE)
        endif()
        add_link_options(${_pricer_lld_flag})
    endif()
endif()

# Probe static-library IPO/LTO support (tests llvm-ar + llvm-ranlib + linker).
# Disabled when PRICER_VEC_REPORT=ON so compile-time vectorization remarks and
# native objdump disassembly run directly on .o/.obj files rather than LLVM bitcode.
set(_pricer_ipo_ok FALSE)
if(NOT PRICER_ENABLE_SANITIZERS AND NOT PRICER_VEC_REPORT)
    check_ipo_supported(RESULT _pricer_ipo_ok OUTPUT _pricer_ipo_err LANGUAGES CXX)
    if(_pricer_ipo_ok)
        message(STATUS "pricer: Clang static-library IPO/LTO enabled for Release builds")
    else()
        message(STATUS "pricer: Clang static-library IPO/LTO unavailable (install llvm + lld); building without IPO")
    endif()
endif()

# Shared Clang compiler/linker flags for pricer and all in-repo consumers.
add_library(pricer_flags INTERFACE)

set(_pricer_arch_flag "")
if(NOT PRICER_PORTABLE)
    set(_pricer_arch_flag -march=native)
endif()

set(_pricer_vec_flags "")
if(PRICER_VEC_REPORT)
    set(_pricer_vec_flags -Rpass=loop-vectorize -Rpass-missed=loop-vectorize)
endif()

target_compile_options(pricer_flags INTERFACE
    ${_pricer_arch_flag}
    -ffp-contract=off
    -Wall
    -Wextra
    -Wpedantic
    -Wconversion
    $<$<CONFIG:Release>:-O3;-fno-math-errno;-fno-trapping-math>
    ${_pricer_vec_flags}
)

if(PRICER_ENABLE_SANITIZERS)
    target_compile_options(pricer_flags INTERFACE
        $<$<CONFIG:Debug>:-O1>
        -g
        -fno-omit-frame-pointer
        -fsanitize=address,undefined
    )
    target_link_options(pricer_flags INTERFACE
        -fsanitize=address,undefined
    )
else()
    target_compile_options(pricer_flags INTERFACE
        $<$<CONFIG:Debug>:-O0;-g>
    )
endif()

# Compiled static library: libpricer
add_library(pricer STATIC
    src/core/types.cpp
    src/core/math.cpp
    src/core/rng.cpp
    src/core/stats.cpp
    src/engines/thread_pool.cpp
    src/engines/black_scholes.cpp
    src/engines/mc_gbm.cpp
    src/engines/mc_heston.cpp
    src/engines/monte_carlo.cpp
)
target_include_directories(pricer
    PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(pricer
    PUBLIC  Threads::Threads
    PRIVATE pricer_flags
)
if(PRICER_USE_CXX26)
    target_compile_features(pricer PUBLIC cxx_std_26)
else()
    target_compile_features(pricer PUBLIC cxx_std_23)
endif()

target_compile_options(pricer PRIVATE -fno-exceptions -fno-rtti)

# Clang Profile-Guided Optimization (scoped to libpricer)
if(PRICER_PGO_MODE STREQUAL "GENERATE")
    find_program(PRICER_LLVM_PROFDATA
        NAMES
            "llvm-profdata-${_pricer_clang_major}"
            llvm-profdata
            llvm-profdata-22
            llvm-profdata-21
            llvm-profdata-20
            llvm-profdata-19
            llvm-profdata-18
    )
    if(NOT PRICER_LLVM_PROFDATA)
        message(FATAL_ERROR
            "PRICER_PGO_MODE=GENERATE requires llvm-profdata (and compiler-rt). "
            "Install LLVM toolchain packages (e.g. MSYS2: mingw-w64-x86_64-llvm "
            "mingw-w64-x86_64-lld mingw-w64-x86_64-compiler-rt; Ubuntu: llvm-19 lld-19).")
    endif()
    file(MAKE_DIRECTORY "${PRICER_PGO_DIR}")
    target_compile_options(pricer PRIVATE
        "-fprofile-generate=${PRICER_PGO_DIR}"
    )
    target_link_options(pricer INTERFACE
        "-fprofile-generate=${PRICER_PGO_DIR}"
    )
    add_custom_target(pgo_merge
        COMMAND "${CMAKE_COMMAND}"
            "-DLLVM_PROFDATA=${PRICER_LLVM_PROFDATA}"
            "-DPGO_DIR=${PRICER_PGO_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/merge_pgo.cmake"
        COMMENT "Merging Clang .profraw files into ${PRICER_PGO_DIR}/merged.profdata"
    )
    message(STATUS "pricer: Clang PGO GENERATE -> ${PRICER_PGO_DIR}")
elseif(PRICER_PGO_MODE STREQUAL "USE")
    if(NOT EXISTS "${PRICER_PGO_DIR}/merged.profdata")
        message(FATAL_ERROR
            "PRICER_PGO_MODE=USE requires '${PRICER_PGO_DIR}/merged.profdata'. "
            "Build with PRICER_PGO_MODE=GENERATE, run pgo_train, then build target 'pgo_merge'.")
    endif()
    target_compile_options(pricer PRIVATE
        "-fprofile-use=${PRICER_PGO_DIR}/merged.profdata"
        -Werror=profile-instr-unprofiled
    )
    message(STATUS "pricer: Clang PGO USE <- ${PRICER_PGO_DIR}/merged.profdata")
endif()

if(PRICER_USE_GOOGLE_BENCHMARK)
    include(FetchContent)
    set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        googlebenchmark
        GIT_REPOSITORY https://github.com/google/benchmark.git
        GIT_TAG v1.9.1
    )
    FetchContent_MakeAvailable(googlebenchmark)
endif()

add_executable(price apps/price.cpp)
target_link_libraries(price PRIVATE pricer pricer_flags)

add_executable(bench_pricer bench/bench_pricer.cpp)
target_link_libraries(bench_pricer PRIVATE pricer pricer_flags)
if(PRICER_USE_GOOGLE_BENCHMARK)
    target_link_libraries(bench_pricer PRIVATE benchmark::benchmark)
    target_compile_definitions(bench_pricer PRIVATE PRICER_USE_GOOGLE_BENCHMARK=1)
endif()

add_executable(pgo_train src/pgo/pgo_train.cpp)
target_link_libraries(pgo_train PRIVATE pricer pricer_flags)

enable_testing()

add_executable(pricer_tests tests/test_pricer.cpp)
target_link_libraries(pricer_tests PRIVATE pricer pricer_flags)
if(PRICER_FAST_TESTS OR PRICER_ENABLE_SANITIZERS)
    target_compile_definitions(pricer_tests PRIVATE PRICER_FAST_TESTS=1)
endif()
add_test(NAME pricer_tests COMMAND pricer_tests)

add_executable(test_no_exceptions tests/test_no_exceptions.cpp)
target_link_libraries(test_no_exceptions PRIVATE pricer pricer_flags)
target_compile_options(test_no_exceptions PRIVATE -fno-exceptions -fno-rtti)
add_test(NAME test_no_exceptions COMMAND test_no_exceptions)

add_test(NAME price_smoke COMMAND price --paths 20000 --threads 1)

if(_pricer_ipo_ok)
    foreach(_t pricer price bench_pricer pgo_train pricer_tests test_no_exceptions)
        set_property(TARGET ${_t} PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
    endforeach()
endif()
