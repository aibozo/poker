cmake_minimum_required(VERSION 3.20)
project(poker_native LANGUAGES CXX)

option(POKER_TIER0_NATIVE "Enable Tier-0 native optimisation flags" ON)

if(POKER_TIER0_NATIVE)
    if(NOT CMAKE_BUILD_TYPE)
        set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    endif()
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Release" "RelWithDebInfo" "Debug" "MinSizeRel")
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang" OR CMAKE_CXX_COMPILER_ID MATCHES "AppleClang")
        set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O1 -DNDEBUG")
    endif()
    set(ENV{OPEN_SPIEL_BUILD_TYPE} "Release")
endif()

find_package(ZLIB REQUIRED)
find_package(Python3 COMPONENTS Interpreter Development Development.Module REQUIRED)

if(NOT pybind11_DIR OR pybind11_DIR STREQUAL "pybind11_DIR-NOTFOUND")
    set(_pybind11_default "${CMAKE_SOURCE_DIR}/../.venv/lib/python3.12/site-packages/pybind11/share/cmake/pybind11")
    get_filename_component(_pybind11_default "${_pybind11_default}" ABSOLUTE)
    message(STATUS "pybind11 default path candidate: ${_pybind11_default}")
    if(EXISTS "${_pybind11_default}/pybind11Config.cmake")
        set(pybind11_DIR ${_pybind11_default} CACHE PATH "pybind11 cmake path" FORCE)
    else()
        execute_process(
            COMMAND ${Python3_EXECUTABLE} -c "import pybind11, pathlib; print(pathlib.Path(pybind11.__file__).resolve().parent / 'share' / 'cmake' / 'pybind11')"
            OUTPUT_VARIABLE pybind11_HINT
            OUTPUT_STRIP_TRAILING_WHITESPACE
        )
        set(pybind11_DIR ${pybind11_HINT} CACHE PATH "pybind11 cmake path" FORCE)
    endif()
endif()
message(STATUS "Using pybind11_DIR=${pybind11_DIR}")
find_package(pybind11 CONFIG REQUIRED)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(ENV{OPEN_SPIEL_BUILD_WITH_ACPC} ON)
set(ENV{OPEN_SPIEL_BUILD_WITH_PYTHON} OFF)
set(ENV{OPEN_SPIEL_BUILD_WITH_HANABI} OFF)
set(ENV{OPEN_SPIEL_BUILD_WITH_JULIA} OFF)
set(ENV{OPEN_SPIEL_BUILD_WITH_LIBNOP} OFF)
set(ENV{OPEN_SPIEL_BUILD_WITH_LIBTORCH} OFF)
set(ENV{OPEN_SPIEL_BUILD_WITH_XINXIN} OFF)
set(ENV{OPEN_SPIEL_BUILD_WITH_ROSHAMBO} OFF)
set(ENV{OPEN_SPIEL_BUILD_WITH_GAMUT} OFF)
set(ENV{OPEN_SPIEL_BUILD_WITH_ORTOOLS} OFF)
set(ENV{OPEN_SPIEL_ENABLE_JAX} OFF)
set(ENV{OPEN_SPIEL_ENABLE_PYTORCH} OFF)
set(ENV{OPEN_SPIEL_ENABLE_PYTHON_MISC} OFF)
set(ENV{BUILD_SHARED_LIB} ON)
set(ENV{OPEN_SPIEL_BUILD_TESTS} OFF)

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../third-party/open_spiel/open_spiel ${CMAKE_BINARY_DIR}/open_spiel_build EXCLUDE_FROM_ALL)

add_library(mccfr_native STATIC
    mccfr/placeholder.cc
    mccfr/cache/null_cache.cc
    mccfr/cache/lmdb_cache.cc
    mccfr/batched_traversal.cc
    mccfr/infoset_serializer.cc
)

target_include_directories(mccfr_native
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_SOURCE_DIR}/../third-party/open_spiel
        ${CMAKE_SOURCE_DIR}/../third-party/open_spiel/open_spiel/json/include
        ${open_spiel_SOURCE_DIR}
)

target_compile_features(mccfr_native PUBLIC cxx_std_20)
target_link_libraries(mccfr_native PUBLIC lmdb ZLIB::ZLIB open_spiel)

pybind11_add_module(poker_mccfr_native MODULE
    python/bindings.cc
)
target_link_libraries(poker_mccfr_native PRIVATE mccfr_native open_spiel)
target_include_directories(poker_mccfr_native PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/../third-party/open_spiel
    ${CMAKE_SOURCE_DIR}/../third-party/open_spiel/open_spiel/abseil-cpp
    ${CMAKE_SOURCE_DIR}/../third-party/open_spiel/open_spiel/json/include
    ${open_spiel_SOURCE_DIR}
)
target_compile_features(poker_mccfr_native PRIVATE cxx_std_20)

add_executable(mccfr_placeholder_test tests/placeholder_test.cc)
target_link_libraries(mccfr_placeholder_test PRIVATE mccfr_native)

add_executable(mccfr_lmdb_cache_test tests/lmdb_cache_test.cc)
target_link_libraries(mccfr_lmdb_cache_test PRIVATE mccfr_native lmdb)

add_executable(mccfr_batched_traversal_placeholder_test tests/batched_traversal_placeholder_test.cc)
target_link_libraries(mccfr_batched_traversal_placeholder_test PRIVATE mccfr_native)

add_executable(mccfr_batched_traversal_parity_test tests/batched_traversal_parity_test.cc)
target_link_libraries(mccfr_batched_traversal_parity_test PRIVATE mccfr_native)
add_executable(mccfr_batched_traversal_scheduler_test tests/batched_traversal_scheduler_test.cc)
target_link_libraries(mccfr_batched_traversal_scheduler_test PRIVATE mccfr_native)

add_executable(mccfr_batched_traversal_determinism_test
    tests/batched_traversal_determinism_test.cc)
target_link_libraries(mccfr_batched_traversal_determinism_test PRIVATE mccfr_native)

add_executable(mccfr_infoset_serializer_test tests/infoset_serializer_test.cc)
target_link_libraries(mccfr_infoset_serializer_test PRIVATE mccfr_native)

add_executable(mccfr_lmdb_map_size_helper tests/lmdb_map_size_helper.cc)
target_link_libraries(mccfr_lmdb_map_size_helper PRIVATE lmdb)

add_executable(mccfr_lmdb_map_size_test tests/lmdb_map_size_test.cc)
add_dependencies(mccfr_lmdb_map_size_test mccfr_lmdb_map_size_helper)


include(CTest)
if(BUILD_TESTING)
    add_test(NAME poker_mccfr_placeholder_test COMMAND mccfr_placeholder_test)
    add_test(NAME poker_mccfr_lmdb_cache_test COMMAND mccfr_lmdb_cache_test)
    add_test(NAME poker_mccfr_traversal_placeholder_test COMMAND mccfr_batched_traversal_placeholder_test)
    add_test(NAME poker_mccfr_traversal_parity_test COMMAND mccfr_batched_traversal_parity_test)
    add_test(NAME poker_mccfr_traversal_scheduler_test COMMAND mccfr_batched_traversal_scheduler_test)
    add_test(NAME poker_mccfr_traversal_determinism_test COMMAND mccfr_batched_traversal_determinism_test)
    add_test(NAME poker_mccfr_infoset_serializer_test COMMAND mccfr_infoset_serializer_test)
    add_test(NAME poker_mccfr_lmdb_map_size_test COMMAND mccfr_lmdb_map_size_test)
endif()
