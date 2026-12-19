// engine/tests/core/ling32_engram_test.cpp - the Engramer suffix-to-logit memory (ling32_engram.h): CPU only, no GPU,
// no model. Builds small synthetic `.safetensors` files by hand (the same four tensors EngramAdapter.save_pretrained
// writes in Python: contexts I32, offsets I64, tokens I32, weights F32) and checks that EngramMemory::load() reads
// them back correctly and that apply() matches, falls back and misses exactly as EngramAdapter._match /
// EngramAdapter.lookup do. The same ~20 checks as ink_engram_test.cpp and q36_engram_test.cpp - the three copies of
// this memory must not drift apart in behaviour, only in the namespace they live in.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "../../src/ling32/ling32_engram.h"

namespace fs = std::filesystem;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

static fs::path scratch_dir() { return fs::temp_directory_path() / "strata_ling32_engram_test"; }

int main() {
    fs::create_directories(scratch_dir());

    // ---- fixture: three stored contexts, max_order 3, min_order observed 1 ----
    //   suffix (5,)      -> correct tokens {9: +2.0}
    //   suffix (7,8)      -> correct tokens {9: +1.0, 10: -0.5}
    //   suffix (1,2,3)    -> correct tokens {4: +3.0}
    // contexts is [rows, max_order] int32, right-padded with -1; offsets is CSR row boundaries into tokens/weights.
    const int64_t max_order = 3;
    std::vector<int32_t> contexts = {
        -1, -1, 5,
        -1, 7, 8,
        1, 2, 3,
    };
    std::vector<int64_t> offsets = {0, 1, 3, 4};
    std::vector<int32_t> tokens = {9, 9, 10, 4};
    std::vector<float> weights = {2.0f, 1.0f, -0.5f, 3.0f};

    auto write_safetensors = [&](const fs::path& path, const std::vector<int32_t>& ctx_data, int64_t rows,
                                  const std::vector<int64_t>& off_data, const std::vector<int32_t>& tok_data,
                                  const std::vector<float>& wgt_data) {
        struct Entry { std::string name, dtype; std::vector<int64_t> shape; std::vector<uint8_t> bytes; };
        std::vector<Entry> entries;
        auto blob_of = [](const void* p, size_t n) { auto* b = static_cast<const uint8_t*>(p);
                                                      return std::vector<uint8_t>(b, b + n); };
        entries.push_back({"contexts", "I32", {rows, max_order},
                            blob_of(ctx_data.data(), ctx_data.size() * sizeof(int32_t))});
        entries.push_back({"offsets", "I64", {static_cast<int64_t>(off_data.size())},
                            blob_of(off_data.data(), off_data.size() * sizeof(int64_t))});
        entries.push_back({"tokens", "I32", {static_cast<int64_t>(tok_data.size())},
                            blob_of(tok_data.data(), tok_data.size() * sizeof(int32_t))});
        entries.push_back({"weights", "F32", {static_cast<int64_t>(wgt_data.size())},
                            blob_of(wgt_data.data(), wgt_data.size() * sizeof(float))});

        std::string header = "{";
        uint64_t off = 0;
        for (size_t i = 0; i < entries.size(); ++i) {
            const auto& e = entries[i];
            const uint64_t begin = off, end = off + e.bytes.size();
            off = end;
            std::string shape_json = "[";
            for (size_t k = 0; k < e.shape.size(); ++k) shape_json += (k ? "," : "") + std::to_string(e.shape[k]);
            shape_json += "]";
            if (i) header += ",";
            header += "\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":" + shape_json +
                      ",\"data_offsets\":[" + std::to_string(begin) + "," + std::to_string(end) + "]}";
        }
        header += "}";

        std::ofstream f(path, std::ios::binary);
        uint64_t n = header.size();
        f.write(reinterpret_cast<const char*>(&n), 8);
        f.write(header.data(), static_cast<std::streamsize>(header.size()));
        for (const auto& e : entries) f.write(reinterpret_cast<const char*>(e.bytes.data()),
                                               static_cast<std::streamsize>(e.bytes.size()));
    };

    const fs::path good_path = scratch_dir() / "good.safetensors";
    write_safetensors(good_path, contexts, 3, offsets, tokens, weights);

    strata::ling32::EngramMemory mem;
    std::string err = strata::ling32::EngramMemory::load(good_path.string(), /*expect_vocab_size=*/32000, mem);
    check(err.empty(), "a well-formed memory loads (" + err + ")");
    check(!mem.empty(), "and is not reported empty");

    // (a) exact single-token suffix match
    {
        std::vector<int32_t> hist = {100, 200, 5};
        std::vector<float> lg(32000, 0.0f);
        mem.apply(hist, lg.data(), 32000, 1.0f);
        check(lg[9] == 2.0f, "suffix (5) adds +2.0 to token 9");
        check(lg[10] == 0.0f, "and leaves token 10 untouched");
    }

    // (b) longest match wins: history ends in (7,8), which is both order-1 "(8)" (no such row) and order-2 "(7,8)"
    {
        std::vector<int32_t> hist = {1, 2, 3, 7, 8};  // also ends in a 3-gram (2,3,7,8)-tail (1,2,3,7,8) - no match
        std::vector<float> lg(32000, 0.0f);
        mem.apply(hist, lg.data(), 32000, 1.0f);
        check(lg[9] == 1.0f, "suffix (7,8) adds +1.0 to token 9");
        check(lg[10] == -0.5f, "and -0.5 to token 10");
        check(lg[4] == 0.0f, "the order-3 row (1,2,3) is not reached: the history's last 3 tokens are (3,7,8)");
    }

    // (c) exact order-3 match when the history's tail really is (1,2,3)
    {
        std::vector<int32_t> hist = {9, 9, 1, 2, 3};
        std::vector<float> lg(32000, 0.0f);
        mem.apply(hist, lg.data(), 32000, 1.0f);
        check(lg[4] == 3.0f, "suffix (1,2,3) adds +3.0 to token 4");
    }

    // (d) a miss leaves every logit exactly as it was
    {
        std::vector<int32_t> hist = {42, 43, 44};
        std::vector<float> lg(32000, 1.25f);
        mem.apply(hist, lg.data(), 32000, 1.0f);
        bool all_untouched = true;
        for (float v : lg) if (v != 1.25f) { all_untouched = false; break; }
        check(all_untouched, "a history matching no stored suffix changes nothing");
    }

    // (e) a too-short history (shorter than the shortest stored order) also misses cleanly
    {
        std::vector<int32_t> hist = {5};  // order-1 IS stored (the (5,) row), so this should still hit
        std::vector<float> lg(32000, 0.0f);
        mem.apply(hist, lg.data(), 32000, 1.0f);
        check(lg[9] == 2.0f, "a history exactly as long as the shortest order still matches");

        std::vector<int32_t> empty_hist;
        std::vector<float> lg2(32000, 0.0f);
        mem.apply(empty_hist, lg2.data(), 32000, 1.0f);
        bool untouched = true;
        for (float v : lg2) if (v != 0.0f) { untouched = false; break; }
        check(untouched, "an empty history matches nothing and crashes nothing");
    }

    // (f) strength scales the correction linearly, including to zero and negative (a kill-switch and a sign-flip)
    {
        std::vector<int32_t> hist = {5};
        std::vector<float> lg_half(32000, 0.0f), lg_zero(32000, 0.0f), lg_neg(32000, 0.0f);
        mem.apply(hist, lg_half.data(), 32000, 0.5f);
        mem.apply(hist, lg_zero.data(), 32000, 0.0f);
        mem.apply(hist, lg_neg.data(), 32000, -1.0f);
        check(lg_half[9] == 1.0f, "strength 0.5 halves the correction (1.0, not 2.0)");
        check(lg_zero[9] == 0.0f, "strength 0 is a no-op even on a match");
        check(lg_neg[9] == -2.0f, "strength -1.0 flips the correction's sign");
    }

    // (g) a vocab size mismatch is refused at load, not discovered later as an out-of-bounds write
    {
        strata::ling32::EngramMemory mem_small;
        std::string e2 = strata::ling32::EngramMemory::load(good_path.string(), /*expect_vocab_size=*/8, mem_small);
        check(!e2.empty(), "a memory whose stored token ids exceed the engine's vocab size is refused at load");
    }

    // (h) malformed files are refused with a reason, not a crash: wrong dtype, mismatched offsets length, and a
    // tokens/weights length mismatch.
    {
        std::vector<int32_t> bad_contexts = contexts;  // reuse the good fixture's shape
        std::vector<int64_t> bad_offsets_short = {0, 1, 3};  // should be rows+1 = 4, not 3
        const fs::path bad_path = scratch_dir() / "bad_offsets.safetensors";
        write_safetensors(bad_path, bad_contexts, 3, bad_offsets_short, tokens, weights);
        strata::ling32::EngramMemory mem_bad;
        std::string e3 = strata::ling32::EngramMemory::load(bad_path.string(), 32000, mem_bad);
        check(!e3.empty(), "offsets of the wrong length is refused, not read past the end of the array");
    }
    {
        std::vector<float> short_weights = {2.0f, 1.0f, -0.5f};  // one fewer than tokens (4)
        const fs::path bad_path2 = scratch_dir() / "bad_weights.safetensors";
        write_safetensors(bad_path2, contexts, 3, offsets, tokens, short_weights);
        strata::ling32::EngramMemory mem_bad2;
        std::string e4 = strata::ling32::EngramMemory::load(bad_path2.string(), 32000, mem_bad2);
        check(!e4.empty(), "tokens/weights length mismatch is refused");
    }
    {
        // offsets not sorted (a negative-length row)
        std::vector<int64_t> bad_offsets_unsorted = {0, 3, 1, 4};
        const fs::path bad_path3 = scratch_dir() / "bad_sort.safetensors";
        write_safetensors(bad_path3, contexts, 3, bad_offsets_unsorted, tokens, weights);
        strata::ling32::EngramMemory mem_bad3;
        std::string e5 = strata::ling32::EngramMemory::load(bad_path3.string(), 32000, mem_bad3);
        check(!e5.empty(), "non-monotonic offsets are refused");
    }

    // (i) a file that does not exist is refused with a reason, same as every other model-file reader in this tree
    {
        strata::ling32::EngramMemory mem_missing;
        std::string e6 = strata::ling32::EngramMemory::load((scratch_dir() / "does_not_exist.safetensors").string(), 32000,
                                                            mem_missing);
        check(!e6.empty(), "a missing file is refused, not a null-pointer read");
    }

    if (g_fail == 0) {
        std::printf("ling32_engram_test: all checks passed (0 failed)\n");
    } else {
        std::printf("ling32_engram_test: %d failed\n", g_fail);
    }
    return g_fail == 0 ? 0 : 1;
}
