// src/museglimmer/muse_main.cpp - strata-muse-glimmer: the Meta Muse Glimmer 1.5 30B engine path on its own.
// The entry-point shape of strata-q36 (src/qwen35/q36_main.cpp): one `run()` behind a thin main().
#include "strata/museglimmer/engine.hpp"

int main(int argc, char** argv) { return strata::muse_glimmer::run(argc, argv); }
