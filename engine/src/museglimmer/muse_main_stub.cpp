// src/museglimmer/muse_main_stub.cpp - the CPU-only build's stand-in for run() (muse_main.cpp includes
// it through the MUSE_HAVE_CUDA define; see this folder's CMakeLists).
//
// The CPU build of this family carries the geometry reader and its metadata test only; the engine
// (muse_engine.cu) is CUDA. The stub keeps `strata-muse-glimmer` linkable on a machine without CUDA
// and says so, the same way the other families' CPU-only paths do.
#include "strata/museglimmer/engine.hpp"

#include <cstdio>

namespace strata::muse_glimmer {

int run(int argc, char** argv) {
    (void) argc;
    (void) argv;
    std::fprintf(stderr,
                 "strata-muse-glimmer: this build has no engine - the Muse Glimmer path is CUDA "
                 "(configure with -DMUSE_CUDA=ON)\n");
    return 2;
}

}  // namespace strata::muse_glimmer
