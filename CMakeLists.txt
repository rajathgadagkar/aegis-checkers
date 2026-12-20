cmake_minimum_required(VERSION 3.16)
project(AegisCheckers VERSION 2.4.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(AEGIS_NATIVE "Enable native CPU optimizations (-march=native / -mcpu=native)" ON)
option(AEGIS_LTO "Enable Link-Time Optimization" ON)
set(AEGIS_ARCH "" CACHE STRING "Optional target architecture for portable builds (e.g. avx2, x86-64-v2)")

find_package(Threads REQUIRED)

set(CORE_SOURCES
    src/bitboard.cpp
    src/zobrist.cpp
    src/board.cpp
    src/movegen.cpp
    src/tb.cpp
    src/book.cpp
    src/eval.cpp
    src/nnue.cpp
    src/tt.cpp
    src/solver.cpp
    src/search.cpp
    src/uci.cpp
)

add_library(aegis_core STATIC ${CORE_SOURCES})
target_include_directories(aegis_core PUBLIC include)
target_link_libraries(aegis_core PUBLIC Threads::Threads)

if(MSVC)
    target_compile_definitions(aegis_core PUBLIC NOMINMAX)
    target_compile_options(aegis_core PRIVATE /W4 /O2)
    if(AEGIS_ARCH STREQUAL "avx2")
        target_compile_options(aegis_core PRIVATE /arch:AVX2)
    endif()
    if(AEGIS_LTO)
        target_compile_options(aegis_core PRIVATE /GL)
        target_link_options(aegis_core INTERFACE /LTCG)
    endif()
else()
    target_compile_options(aegis_core PRIVATE -Wall -Wextra -Wpedantic -O3)
    if(AEGIS_ARCH STREQUAL "avx2")
        target_compile_options(aegis_core PRIVATE -mavx2 -mbmi -mbmi2 -mfma -mpopcnt)
    elseif(AEGIS_ARCH)
        target_compile_options(aegis_core PRIVATE "-march=${AEGIS_ARCH}")
    elseif(AEGIS_NATIVE)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64|ARM64")
            target_compile_options(aegis_core PRIVATE -mcpu=native)
        else()
            target_compile_options(aegis_core PRIVATE -march=native)
        endif()
    endif()
    if(AEGIS_LTO)
        target_compile_options(aegis_core PRIVATE -flto)
        target_link_options(aegis_core INTERFACE -flto)
    endif()
endif()

add_executable(aegis-checkers src/main.cpp)
target_link_libraries(aegis-checkers PRIVATE aegis_core)

add_executable(aegis-tbgen tools/tb_gen.cpp)
target_link_libraries(aegis-tbgen PRIVATE aegis_core)

add_executable(aegis-nnue-trainer tools/nnue_trainer.cpp)
target_link_libraries(aegis-nnue-trainer PRIVATE aegis_core)

enable_testing()
add_executable(aegis-tests tests/test_engine.cpp)
target_link_libraries(aegis-tests PRIVATE aegis_core)
add_test(NAME AegisCheckersTests COMMAND aegis-tests WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
