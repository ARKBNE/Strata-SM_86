# strata-muse-glimmer: the Meta Muse Glimmer 1.5 30B GGUF engine. Standalone like src/ling32:
#
#   cmake -S engine/src/museglimmer -B build-museglimmer -DMUSE_CUDA=ON [-DMUSE_CUDA_ARCH=86]
#   cmake --build build-museglimmer -j && ctest --test-dir build-museglimmer --output-on-failure
#
# MUSE_CUDA=OFF builds the CPU parts only (the geometry reader and its metadata test); ON adds
# strata-muse-glimmer and the CUDA engine. The CPU-only build is what `python tools/check` and the
# cpu-check preset exercise; the CUDA build is the one the task's Step 4 asks for.
cmake_minimum_required(VERSION 3.24)
project(strata_muse_glimmer LANGUAGES C CXX)

# The engine version, read from the shared project line exactly as src/ling32 does it.
set(MUSE_VERSION "" CACHE STRING "override of the engine version (empty: read engine/CMakeLists.txt)")
if(NOT MUSE_VERSION)
  file(READ "${CMAKE_CURRENT_SOURCE_DIR}/../../CMakeLists.txt" _shared_cmake)
  string(REGEX MATCH "project\\(strata VERSION ([0-9]+(\\.[0-9]+)*)" _ "${_shared_cmake}")
  set(MUSE_VERSION "${CMAKE_MATCH_1}")
endif()
if(NOT MUSE_VERSION)
  message(FATAL_ERROR "strata-muse-glimmer: no engine version found in engine/CMakeLists.txt")
endif()
message(STATUS "strata-muse-glimmer version ${MUSE_VERSION}")

option(MUSE_CUDA "Build the CUDA engine (strata-muse-glimmer)" OFF)
set(MUSE_CUDA_ARCH "86" CACHE STRING "CUDA architectures (semicolon list)")
get_filename_component(engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Threads REQUIRED)

# --- the shared CPU core: the GGUF reader and the Q4_K dequantiser are header-only. In the engine tree
# they arrive as the strata_artifact INTERFACE target (with the project's warning flags); standalone,
# the same header-only dependency is the include directory (the ling32_core pattern).
add_library(muse_core STATIC muse_gguf.cpp)
target_include_directories(muse_core PUBLIC ${engine_root}/include)
if(TARGET strata_artifact)
  target_link_libraries(muse_core PUBLIC strata_artifact)
endif()

# One executable, two forms. With MUSE_CUDA the sources are the CUDA ones (the entry point and the
# engine); without, `run()` has no definition anywhere and the exe would not link, so the CPU build
# compiles the same main against a stub that reports the family as CUDA-only. The CUDA architectures
# are set BEFORE the first target exists (the same rule ling32's CMakeLists states at its line 29),
# so the property is never empty at generation time.
if(MUSE_CUDA)
  set(CMAKE_CUDA_ARCHITECTURES ${MUSE_CUDA_ARCH})
  set(CMAKE_CUDA_STANDARD 17)
  add_executable(strata-muse-glimmer muse_main.cpp muse_engine.cu)
else()
  add_executable(strata-muse-glimmer muse_main.cpp ${CMAKE_CURRENT_SOURCE_DIR}/muse_main_stub.cpp)
endif()
target_compile_definitions(strata-muse-glimmer PRIVATE MUSE_VERSION="${MUSE_VERSION}")
target_link_libraries(strata-muse-glimmer PRIVATE muse_core)

enable_testing()

# The metadata test: synthetic GGUF headers, no model, no GPU (the q36_metadata_test pattern). The engine
# tree's own CMakeLists registers the same target; this one exists so the standalone build is complete.
if(NOT TARGET muse_gguf_metadata_test)
  add_executable(muse_gguf_metadata_test muse_gguf_metadata_test.cpp)
  target_link_libraries(muse_gguf_metadata_test PRIVATE muse_core)
  add_test(NAME muse_gguf_metadata_test COMMAND muse_gguf_metadata_test)
endif()

if(MUSE_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  target_include_directories(strata-muse-glimmer PRIVATE ${engine_root}/include ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_options(strata-muse-glimmer PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
  target_link_libraries(strata-muse-glimmer PRIVATE CUDA::cudart Threads::Threads)
  set_target_properties(strata-muse-glimmer PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
  # the sampler the serve protocol reuses from the Hy4-Flash GGUF engine
  target_sources(strata-muse-glimmer PRIVATE ${engine_root}/src/hy4flash_gguf/sampler.cpp)
endif()
