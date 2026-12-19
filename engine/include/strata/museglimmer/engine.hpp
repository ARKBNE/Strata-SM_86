// include/strata/museglimmer/engine.hpp - the public entry point of the strata-muse-glimmer program.
//
// `run(argc, argv)` loads a Muse Glimmer 1.5 GGUF, serves it, and returns the process status: the
// `--serve` line protocol (GEN / STOP / QUIT, READY / token ids / ERR, the same shape hy4-flash's serve.cpp
// uses) or the direct-generation CLI (`--tokens`, `--temp`, `--top-k`, `--top-p`, `--greedy`, `--seed`).
// Text only in this phase: no mmproj, no DFlash-2 drafter (both deferred, see the task file).
#pragma once

namespace strata::muse_glimmer {

int run(int argc, char** argv);

}  // namespace strata::muse_glimmer
