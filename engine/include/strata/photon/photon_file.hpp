// include/strata/photon/photon_file.hpp - the PHOTON v1 container and its HierGen sidecar (docs/photon-investigation.md §2).
//
// A `.photon` is   b"PHOTON1\n"   <u64 header length>   JSON header (<= 128 KiB)   padding to a 4 KiB boundary
//                 base.gguf (the model's own GGUF, unaltered)   hierarchy.gguf (the HierGen sidecar),
// each member 4 KiB aligned and described by an entry {name, offset, size, sha256} of the header.
//
// This header does three things and no more:
//   * parse the container (magic, header length, JSON, alignment) and keep the member table,
//   * parse the small JSON header itself (no JSON library here: the keys are fixed and the reader is short),
//   * read one member's bytes out of the container, so a sidecar (1.3 MiB in the published file) can be checked
//     or handed to the GGUF reader on its own.
//
// The sidecar's GGUF header is read by the reader that already exists (`strata/artifact/gguf_reader.hpp`, v3) once
// its bytes are on disk; `SidecarTensors` and `load_sidecar()` (photon_file.cpp) do the validation of §2.2.
#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace strata::photon {

constexpr uint64_t kAlignment = 4096;          // every member starts on a 4 KiB boundary
constexpr uint64_t kHeaderLimit = 128 * 1024;  // the JSON header may not be longer than this
constexpr char kMagic[8] = {'P', 'H', 'O', 'T', 'O', 'N', '1', '\n'};

inline uint64_t photon_align(uint64_t n) { return (n + kAlignment - 1) / kAlignment * kAlignment; }

/// One member of the container.
struct Member {
    std::string name;
    uint64_t offset = 0;
    uint64_t size = 0;
    std::string sha256;   // as the container declares it
};

/// `runtime.hierarchy`: the training settings the sidecar was made with, and the hashes it belongs to.
struct Hierarchy {
    std::string weights;        // the member that carries them ("hierarchy.gguf")
    std::string source_sha256;  // the sha256 of the base GGUF the hierarchy belongs to
    std::string weights_sha256;
    uint64_t chunk_size = 0;
    uint64_t prefix_tokens = 0;
    uint64_t training_steps = 0;
    uint64_t prompt_tail_tokens = 0;
    uint64_t retrieval_tokens = 0;
    uint64_t tool_context_tokens = 0;
    uint64_t active_turn_tokens = 0;
    std::string calibration;    // the raw `photon.calibration` JSON text of the sidecar, when there is one
};

/// A PHOTON v1 container: the header, the member table and a reader for one member's bytes.
class PhotonFile {
public:
    bool open(const std::string& path, std::string& err) {
        close();
        path_ = path;
        std::ifstream in(path, std::ios::binary);
        if (!in) { err = "cannot open " + path; return false; }
        char magic[8]{};
        in.read(magic, 8);
        if (!in || std::memcmp(magic, kMagic, 8) != 0) {
            err = "not a PHOTON v1 container (the first 8 bytes are not \"PHOTON1\\n\"): " + path;
            return false;
        }
        uint8_t len[8]{};
        in.read(reinterpret_cast<char*>(len), 8);
        if (!in) { err = "the container header is truncated"; return false; }
        uint64_t n = 0;
        std::memcpy(&n, len, 8);
        if (n == 0 || n > kHeaderLimit) {
            err = "the container header length " + std::to_string(n) + " is outside 1.." + std::to_string(kHeaderLimit);
            return false;
        }
        std::string json(static_cast<size_t>(n), '\0');
        in.read(json.data(), static_cast<std::streamsize>(n));
        if (!in) { err = "the container header is truncated"; return false; }
        header_json_ = std::move(json);
        if (!parse(err)) return false;
        return true;
    }

    void close() {
        path_.clear();
        header_json_.clear();
        members_.clear();
        hierarchy_ = Hierarchy{};
        version_ = 0;
        payload_start_ = 0;
    }

    /// One member's bytes, read from the container (a member is a plain region: nothing is decompressed).
    bool read_member(const Member& m, std::vector<uint8_t>& out, std::string& err) const {
        if (m.offset + m.size > payload_end_) {
            err = "member " + m.name + " runs past the end of " + path_;
            return false;
        }
        std::ifstream in(path_, std::ios::binary);
        if (!in) { err = "cannot open " + path_; return false; }
        in.seekg(static_cast<std::streamoff>(payload_start_ + m.offset));
        out.resize(static_cast<size_t>(m.size));
        if (m.size) in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(m.size));
        if (m.size && !in) { err = "member " + m.name + " is truncated"; return false; }
        return true;
    }

    const std::string& path() const noexcept { return path_; }
    const std::string& header_json() const noexcept { return header_json_; }
    uint64_t version() const noexcept { return version_; }
    uint64_t payload_start() const noexcept { return payload_start_; }
    const std::vector<Member>& members() const noexcept { return members_; }
    const Hierarchy& hierarchy() const noexcept { return hierarchy_; }

    /// The member named `name`, or nullptr.
    const Member* member(const std::string& name) const {
        for (const Member& m : members_) if (m.name == name) return &m;
        return nullptr;
    }

    /// The member that carries the hierarchy: `runtime.hierarchy.weights`, else the last entry.
    const Member* sidecar() const {
        if (const Member* m = member(hierarchy_.weights)) return m;
        return members_.empty() ? nullptr : &members_.back();
    }

private:
    bool parse(std::string& err);

    std::string path_;
    std::string header_json_;
    uint64_t version_ = 0;
    uint64_t payload_start_ = 0;
    uint64_t payload_end_ = 0;
    std::vector<Member> members_;
    Hierarchy hierarchy_;
};

}  // namespace strata::photon

// The JSON of the container header is parsed in src/photon/photon_file.cpp with a fixed-key reader: the header's
// shape is published (`format`, `version`, `entries[]`, `runtime{source, hierarchy, ...}`) and nothing in it needs
// a general parser, so the engine gains no dependency for it.  Returns "" for a key that is absent.
namespace strata::photon {

/// The value of `"key"` inside the object `pos` points at, as a string, a number or the verbatim text of an
/// object/array.  `pos` ends after the value (and after the closing `}` when the object is left open).
std::string json_value(const std::string& s, size_t& pos, const char* key);
/// The value of `"key"`, parsed as a non-negative integer.  False when the key is absent or not a number.
bool json_number(const std::string& s, size_t& pos, const char* key, uint64_t& out);

}  // namespace strata::photon