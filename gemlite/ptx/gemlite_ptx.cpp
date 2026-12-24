// SPDX-License-Identifier: Apache-2.0
#include "gemlite_ptx.h"
#include "autotune.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <deque>
#include <vector>
#include <string_view>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include <linux/if_alg.h>
#include <sys/socket.h>
#include <unistd.h>

using json = nlohmann::json;
namespace fs = std::filesystem;
namespace tune = gemlite_ptx::tuning;

namespace {
thread_local std::string error;

void require(bool ok, const std::string& message) {
    if (!ok)
        throw std::runtime_error(message);
}

void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

void check(CUresult status, const char* where) {
    if (status == CUDA_SUCCESS)
        return;
    const char* detail = nullptr;
    cuGetErrorString(status, &detail);
    throw std::runtime_error(std::string(where) + ": " + (detail ? detail : std::to_string(status)));
}

std::string read_file(const fs::path& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f || f.tellg() < 0)
        throw std::runtime_error("Cannot open " + path.string());
    std::string bytes(static_cast<size_t>(f.tellg()), '\0');
    if (!f.seekg(0).read(bytes.data(), bytes.size()))
        throw std::runtime_error("Cannot read " + path.string());
    return bytes;
}

std::string_view skip_space(std::string_view text) {
    text.remove_prefix(std::min(text.size(), text.find_first_not_of(" \r\n\t")));
    return text;
}

// Elide only numeric audit arrays and defer numeric calibration tables.
// Preserve unusual or escaped JSON for the normal parser. The manifest is
// trusted and the cold section is still checked before a fallback is used.
struct Manifest {
    struct Sample {
        double blocks, waves, n, k, cost;
    };
    using Samples = std::unordered_map<std::string, std::vector<Sample>>;
    Samples samples;
    bool loaded = false;
    json data;
    std::string calibration;

    void load(std::string raw) {
        const std::string_view src(raw);
        std::string hot;
        size_t copied = 0;
        for (size_t i = 0; (i = src.find('"', i)) != src.npos;) {
            const size_t start = ++i;
            for (; i < src.size() && src[i] != '"'; ++i)
                if (src[i] == '\\') ++i;
            if (i >= src.size()) break;
            const auto key = src.substr(start, i++ - start);
            if (key != "validated_shapes" && key != "profiles") continue;
            auto rest = skip_space(src.substr(i));
            if (rest.empty() || rest.front() != ':') continue;
            rest = skip_space(rest.substr(1));
            if (rest.empty()) continue;
            size_t end;
            if (key == "validated_shapes" && rest.front() == '[') {
                size_t depth = 0;
                for (end = 0; end < rest.size(); ++end) {
                    char c = rest[end];
                    if (c == '[') ++depth;
                    else if (c == ']') {
                        if (!--depth) break;
                    } else if ((c < '0' || c > '9') && c != ',' && c != ' ' &&
                               c != '\n' && c != '\t' && c != '\r') break;
                }
                if (end == rest.size() || depth != 0) continue;
            } else if (key == "profiles" && rest.front() == '{' && calibration.empty()) {
                // The tile_knn profiles object contains filename -> numeric rows.
                end = rest.find_first_of("{}\\", 1);
                if (end == rest.npos || rest[end] != '}' ||
                    rest.substr(0, end).find(".ptx\"") == rest.npos) continue;
                calibration = rest.substr(0, end + 1);
            } else continue;
            if (end == rest.npos) continue;
            const size_t pos = src.size() - rest.size();
            hot.append(src.substr(copied, pos - copied));
            hot.append(rest.front() == '[' ? "[]" : "{}");
            copied = i = pos + end + 1;
        }
        if (copied) {
            hot.append(src.substr(copied));
            data = json::parse(hot);
        } else {
            data = json::parse(raw);
        }
        require(data.at("schema") == 1, "Unknown manifest schema");
    }

    // Called under the dispatch lock. The large timing corpus is
    // decoded only for a true miss and kept in numeric form thereafter.
    const Samples& load_calibration(int sms) {
        if (loaded) return samples;
        auto& stored = data.at("fallback").at("profiles");
        json parsed;
        if (!calibration.empty()) parsed = json::parse(calibration);
        const auto& rows = calibration.empty() ? stored : parsed;
        require(rows.is_object(), "Invalid PTX fallback profiles");
        Samples by_file;
        for (auto it = rows.begin(); it != rows.end(); ++it) {
            auto& points = by_file[it.key()];
            require(it->is_array() && !it->empty(), "Missing PTX fallback samples");
            points.reserve(it->size());
            for (const auto& p : *it) {
                require(p.is_array() && p.size() == 4, "Malformed PTX sample");
                int count = p[0], n = p[1], k = p[2];
                double us = p[3];
                require(count > 0 && n > 0 && k > 0 && us > 0 && std::isfinite(us),
                        "Invalid PTX sample");
                points.push_back({std::log2(count), std::log2(1 + (count-1)/sms),
                                  std::log2(n), std::log2(k),
                                  us / k / std::sqrt(std::max(sms,count))});
            }
        }
        samples.swap(by_file);
        stored = nullptr;
        std::string().swap(calibration);
        loaded = true;
        return samples;
    }
};

// Linux kernel SHA-256 keeps the shared object independent of libcrypto.
std::string sha256(std::string_view body) {
    struct FD {
        int fd;
        ~FD() {
            if (fd >= 0)
                close(fd);
        }
    };
    FD alg{socket(AF_ALG, SOCK_SEQPACKET | SOCK_CLOEXEC, 0)};
    sockaddr_alg addr{};
    addr.salg_family = AF_ALG;
    std::memcpy(addr.salg_type, "hash", 5);
    std::memcpy(addr.salg_name, "sha256", 7);
    require(alg.fd >= 0 && bind(alg.fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0,
            "Cannot open Linux SHA-256 provider");
    FD op{accept4(alg.fd, nullptr, nullptr, SOCK_CLOEXEC)};
    unsigned char digest[32];
    require(op.fd >= 0, "Cannot initialize PTX hash");
    while (!body.empty()) {
        auto sent = send(op.fd, body.data(), body.size(), MSG_MORE);
        if (sent < 0 && errno == EINTR) continue;
        require(sent > 0, "Cannot hash PTX body");
        body.remove_prefix(static_cast<size_t>(sent));
    }
    ssize_t n;
    do { n = read(op.fd, digest, sizeof(digest)); } while (n < 0 && errno == EINTR);
    require(n == sizeof(digest), "Cannot read PTX hash");
    const char* hex = "0123456789abcdef";
    std::string result;
    result.reserve(64);
    for (auto byte : digest) {
        result += hex[byte >> 4];
        result += hex[byte & 15];
    }
    return result;
}

unsigned bucket(unsigned dim) {
    unsigned bound = 1;
    while (bound < dim)
        bound *= 2;
    return bound;
}

// One contract per supported calling convention. Manifest names select an
// ABI, never arbitrary PTX parameter layouts. Standalone legacy exports use
// the same format without needing a second metadata file.
constexpr const char* legacy_operation = "dense_nvfp4_bf16";
constexpr glptx_format formats[] = {
    {"dense_nvfp4_v1", "fp8e4nv", "bf16", "fp32", 4, 4, 16, true, 256, 16}
};

const glptx_format& format_by_abi(const std::string& abi) {
    for (const auto& format : formats)
        if (abi == format.abi) return format;
    throw std::runtime_error("Unsupported dense PTX ABI: " + abi);
}

struct Operation {
    std::string name;
    const glptx_format* format = nullptr;

    void select(json& doc, const char* requested) {
        const std::string primary = doc.value("default_operation", legacy_operation);
        name = requested ? requested : primary;
        if (doc.contains("operations")) {
            const auto& ops = doc.at("operations");
            require(ops.is_object() && ops.contains(name), "Unknown PTX operation: " + name);
            const auto& op = ops.at(name);
            const auto& f = format_by_abi(op.at("abi").get_ref<const std::string&>());
            require(op.at("kernel_type") == "dense" &&
                    op.at("activation_bits") == f.activation_bits && op.at("weight_bits") == f.weight_bits &&
                    op.at("group_size") == f.group_size && op.at("has_alpha") == bool(f.has_alpha) &&
                    op.at("scale_dtype") == f.scale_dtype && op.at("output_dtype") == f.output_dtype &&
                    op.at("acc_dtype") == f.acc_dtype && op.at("k_alignment") == f.k_alignment &&
                    op.at("scale_row_multiple") == f.scale_row_multiple,
                    "Incompatible dense operation descriptor: " + name);
            format = &f;
            if (op.contains("weight_layout")) doc["weight_layout"] = op.at("weight_layout");
        } else {
            require(name == legacy_operation, "Missing operation descriptor: " + name);
            format = &formats[0];
        }
        // Unscoped schema-1 calibration data belongs only to the default operation.
        if (!doc.contains("ranking")) doc["ranking"] = json::array();
        auto& ranks = doc.at("ranking");
        require(ranks.is_array(), "Invalid PTX ranking");
        ranks.erase(std::remove_if(ranks.begin(), ranks.end(), [&](const json& row) {
            return row.value("operation", primary) != name;
        }), ranks.end());
        if (doc.contains("fallback") && doc.at("fallback").value("operation", primary) != name)
            doc.erase("fallback");
    }
};

bool supports(const json& meta, int m, int n, int k) {
    const auto& rule = meta.at("constraints");
    auto tile = rule.at("mnk_multiple").get<std::array<int, 3>>();
    // The W64 packer covers 64 columns per block, even for smaller GEMM tiles.
    if (meta.at("layout") == "gemlite_nvfp4_w64_lane4" && n % 64 != 0)
        return false;
    return (meta.at("layout") == "gemlite_2d_e4m3_g16" ||
            meta.at("layout") == "gemlite_nvfp4_w64_lane4") &&
           rule.at("fixed_nk").is_null() && (m == 0 || !rule.contains("fixed_m") || rule.at("fixed_m") == m) &&
           rule.at("index_bits") == 32 && rule.at("pointer_alignment") == 16 && tile[0] > 0 &&
           tile[1] > 0 && tile[2] > 0 &&
           (m == 0 || rule.value("m_tail", false) || m % tile[0] == 0) &&
           n % tile[1] == 0 && k % tile[2] == 0 &&
           rule.value("k_splits", 1) > 0 && k / tile[2] >= rule.value("k_splits", 1);
}

struct Artifact {
    json header;
    std::string source;
    size_t offset;
    const char* body() const { return source.c_str() + offset; }
};

// A mixed manifest must fix the physical layout before choosing a GEMM by M.
bool accepts_layout(const json& manifest, const json& variant) {
    return !manifest.contains("weight_layout") ||
           manifest.at("weight_layout") == variant.at("layout");
}

// Selection runs once during plan construction. No work is added to glptx_launch.
const json* candidate(const json& manifest, const json& file, int m, int n, int k) {
    for (const auto& v : manifest.at("variants"))
        if (v.at("file") == file && accepts_layout(manifest, v) && supports(v, m, n, k))
            return &v;
    return nullptr;
}
// Profiles specialize this entry point's operation. Legacy rankings still
// cover shapes outside the profile and remain usable without profiles.
const json* dispatch_profile(const json& manifest, const Operation& op, int sms, const std::string& gpu,
                             const std::string& target) {
    if (!manifest.contains("dispatch_profiles"))
        return nullptr;
    const auto& profiles = manifest.at("dispatch_profiles");
    require(profiles.is_array(), "Invalid dispatch_profiles");
    const json* match = nullptr;
    for (const auto& p : profiles) {
        // Schema 1 originally had only dense profiles. Filter by type before
        // reading any operation-specific fields or parsing shape keys.
        if (p.contains("kernel_type") && p.at("kernel_type") != "dense")
            continue;
        if (p.at("operation") != op.name || p.at("target") != target ||
            p.at("gpu") != gpu || p.at("sm_count") != sms ||
            p.at("layout") != manifest.at("weight_layout"))
            continue;
        require(!match, "Ambiguous PTX dispatch profile");
        require(!p.contains("rules") || p.at("rules").is_array(),
                "Invalid PTX dispatch rules");
        match = &p;
    }
    return match;
}

bool in_range(const json& range, int dim) {
    require(range.is_array() && range.size() == 2 &&
                range[0].is_number_integer() && range[1].is_number_integer() &&
                range[0] > 0 && range[0] <= range[1] && range[1] <= INT32_MAX,
            "Invalid PTX dispatch interval");
    return range[0] <= dim && dim <= range[1];
}

const json* dispatch_rule(const json& manifest, const json& profile, int m, int n, int k) {
    const json* selected = nullptr;
    for (const auto& rule : profile.at("rules")) {
        require(rule.is_object() && rule.size() == 4 && rule.at("file").is_string(),
                "Invalid PTX dispatch rule");
        const bool match_m = in_range(rule.at("m_range"), m);
        const bool match_k = in_range(rule.at("k_range"), k);
        const bool match_n = in_range(rule.at("n_range"), n);
        if (match_m && match_k && match_n) {
            require(!selected, "Overlapping PTX dispatch rules");
            selected = candidate(manifest, rule.at("file"), m, n, k);
            require(selected, "Unknown or incompatible PTX dispatch target");
        }
    }
    return selected;
}

double log_gap(int a, int b) {
    return std::abs(std::log2(static_cast<double>(a) / b));
}

// A sample records [grid blocks, N, K, median GEMM microseconds]. Compare
// blocks per grid and groups of SM-count blocks, then distinguish memory shapes.
// Equal launches across M tails share a single calibration point.
double estimate(const std::vector<Manifest::Sample>& samples, int blocks, int n, int k, int sms) {
    const double lb = std::log2(blocks), lw = std::log2(1 + (blocks-1)/sms);
    const double ln = std::log2(n), lk = std::log2(k);
    using Point = std::pair<double, double>;
    std::array<Point, 3> best;
    best.fill({std::numeric_limits<double>::infinity(), 0.0});
    for (const auto& p : samples) {
        const double d = std::abs(lb-p.blocks) + 0.5 * std::abs(lw-p.waves) +
                         0.25 * std::abs(ln-p.n) + 0.05 * std::abs(lk-p.k);
        if (d >= best.back().first) continue;
        Point x{d, p.cost};
        for (auto& b : best)
            if (x.first < b.first)
                std::swap(b, x);
    }
    double weighted = 0, total = 0;
    for (auto [d, cost] : best) {
        if (!std::isfinite(d))
            break;
        const double w = 1.0 / ((d + 0.025) * (d + 0.025));
        weighted += w * cost;
        total += w;
    }
    return weighted / total * k * std::sqrt(std::max(sms, blocks));
}

const json* fallback_variant(Manifest& source, const std::string& gpu, int sms,
                             int m, int n, int k) {
    const auto& manifest = source.data;
    const auto& cfg = manifest.at("fallback");
    if (cfg.at("gpu") != gpu)
        return nullptr;
    const auto& layout = cfg.at("layout");
    const auto& policy = cfg.at("policy");
    const json* winner = nullptr;
    double score = std::numeric_limits<double>::infinity();
    if (policy == "tile_knn_v2" || policy == "tile_knn_v1") {
        require(sms > 0 && cfg.at("sm_count") == sms, "Wrong SM count for PTX fallback");
        const auto& profiles = source.load_calibration(sms);
        for (const auto& v : manifest.at("variants")) {
            auto p = profiles.find(v.at("file").get<std::string>());
            if (p == profiles.end() || v.at("layout") != layout ||
                !accepts_layout(manifest, v) || !supports(v, m, n, k))
                continue;
            const auto tile = v.at("constraints").at("mnk_multiple").get<std::array<int, 3>>();
            const int blocks = (1 + (m - 1) / tile[0]) * (n / tile[1]);
            // Large prefill tiles can leave a nearly empty final wave on small
            // grids. Apply this offline threshold only to unranked shapes.
            if (blocks / sms < v.value("fallback_min_blocks_per_sm", 0))
                continue;
            // If two estimates are close, favor less waste in a partial first M tile.
            const double waste = policy == "tile_knn_v2" ? std::max(1.0, double(tile[0]) / m) : 1.0;
            const double s = estimate(p->second, blocks, n, k, sms) * std::pow(waste, 0.03);
            if (s < score) {
                winner = &v;
                score = s;
            }
        }
    } else {
        require(policy == "nearest_v1", "Unknown PTX fallback policy");
        int undershoots = 4;
        for (const auto& row : manifest.at("ranking")) {
            if (row.at("gpu") != gpu)
                continue;
            const auto range = row.at("m_range").get<std::array<int, 2>>();
            const auto ref = row.at("reference_nk").get<std::array<int, 2>>();
            require(ref[0] > 0 && ref[1] > 0 && row.at("ceil_pow2_nk") ==
                        json::array({bucket(ref[0]), bucket(ref[1])}), "Invalid PTX reference N,K");
            const int rm = std::clamp(m, range[0], range[1]);
            const double d = 3 * log_gap(m, rm) + log_gap(n, ref[0]) + log_gap(k, ref[1]);
            const int below = (rm < m) + (ref[0] < n) + (ref[1] < k);
            if (d > score || (d == score && below >= undershoots))
                continue;
            for (const auto& file : row.at("fastest_first")) {
                const auto* v = candidate(manifest, file, m, n, k);
                if (v && v->at("layout") == layout) {
                    winner = v;
                    score = d;
                    undershoots = below;
                    break;
                }
            }
        }
    }
    return winner;
}

// Packing has no M dimension. All modules of a layout share a weight
// format, so any compatible module can provide its packer.
const json& select_packer(const json& manifest, const std::string& gpu,
                          int n, int k, bool supported) {
    const auto& variants = manifest.at("variants");
    require(!variants.empty(), "Empty PTX manifest");
    const auto& layout = manifest.contains("weight_layout") ? manifest.at("weight_layout")
                                                           : variants.front().at("layout");
    if (!supported) {
        for (const auto& row : manifest.at("ranking"))
            supported |= row.at("gpu") == gpu;
        if (manifest.contains("fallback"))
            supported |= manifest.at("fallback").at("gpu") == gpu;
    }
    require(supported, "No PTX packing profile for this GPU");
    const json* result = nullptr;
    for (const auto& v : variants) {
        if (v.at("layout") != layout) {
            require(manifest.contains("weight_layout"), "Mixed PTX layouts require weight_layout");
            continue;
        }
        if (!result && supports(v, 0, n, k))
            result = &v;
    }
    require(result, "No compatible PTX weight layout for N and K");
    return *result;
}

const json* select_variant(Manifest& source, const json* profile, int sms,
                           const std::string& name, int m, int n, int k, bool required) {
    const auto& manifest = source.data;
    if (profile && profile->contains("rules")) {
        if (const auto* v = dispatch_rule(manifest, *profile, m, n, k))
            return v;
    }
    const json key = {bucket(m), bucket(n), bucket(k)};
    const json nk = {bucket(n), bucket(k)};
    const json* ranking = nullptr;
    for (const auto& row : manifest.at("ranking")) {
        if (row.at("gpu") != name)
            continue;
        bool match;
        if (row.contains("m_range")) {
            const auto range = row.at("m_range").get<std::array<int, 2>>();
            require(range[0] > 0 && range[0] <= range[1], "Invalid M interval");
            match = range[0] <= m && m <= range[1] &&
                    row.at("ceil_pow2_nk") == nk;
        } else {
            match = row.at("ceil_pow2_mnk") == key;
        }
        if (match) {
            require(!ranking, "Ambiguous manifest ranking");
            ranking = &row;
        }
    }
    const json* selected = nullptr;
    // A power-of-two bucket can span nearly a factor of two. A calibrated
    // profile can prefer its estimator outside the ranking's neighborhood.
    // Retain the rank if the estimate has no compatible candidate.
    const bool use_fallback = manifest.contains("fallback") &&
        (required || manifest.at("fallback").value("sm_count", sms) == sms);
    if (ranking && profile && profile->contains("max_reference_ratio") &&
            ranking->contains("reference_nk") && use_fallback) {
        const auto ref = ranking->at("reference_nk").get<std::array<int, 2>>();
        const double limit = profile->at("max_reference_ratio");
        require(ref[0] > 0 && ref[1] > 0 && std::isfinite(limit) && limit >= 1,
                "Invalid ranking reference or distance limit");
        if (std::max(log_gap(n, ref[0]), log_gap(k, ref[1])) > std::log2(limit))
            selected = fallback_variant(source, name, sms, m, n, k);
    }
    if (ranking && !selected) {
        for (const auto& file : ranking->at("fastest_first")) {
            selected = candidate(manifest, file, m, n, k);
            if (selected)
                break;
        }
    }
    if (!selected && use_fallback) {
        selected = fallback_variant(source, name, sms, m, n, k);
    }
    if (!selected && required) {
        const auto& variants = manifest.at("variants");
        if (!variants.empty() && std::none_of(variants.begin(), variants.end(), [&](const json& v) {
                return accepts_layout(manifest, v) && supports(v, m, n, k);
            })) throw std::runtime_error("No compatible full tile in manifest");
        require(ranking, "No offline ranking or compatible fallback for " + std::string(name) +
                             " MNK bucket " + key.dump());
        throw std::runtime_error("No compatible full tile in manifest");
    }
    return selected;
}

void check_dimensions(const glptx_format& f, int m, int n, int k) {
    require(m >= 0 && n > 0 && k > 0 && k % f.k_alignment == 0 && int64_t(m) * k < (1LL << 31) &&
                int64_t(n) * k < (1LL << 31) && int64_t(m) * n < (1LL << 31),
            "Unsupported NVFP4 dimensions or scale alignment");
}

struct ShapeDense {
    int m, n, k;

    std::string str() const {
        return std::to_string(m) + "x" + std::to_string(k) + "x" + std::to_string(n);
    }
    size_t hash() const {
        const uint64_t mn = (uint64_t(uint32_t(m)) << 32) | uint32_t(n);
        uint64_t h = mn * 0x9e3779b185ebca87ULL + uint64_t(k) * 0xc2b2ae3d27d4eb4fULL;
        h ^= h >> 32;
        return (h * 0x165667b19e3779f9ULL) >> 32;
    }

    bool operator==(const ShapeDense& other) const noexcept {
        return m == other.m && n == other.n && k == other.k;
    }
};

struct ShapeDenseHash {
    size_t operator()(const ShapeDense& s) const noexcept {
        return s.hash();
    }
};

ShapeDense parse_dense_shape(const glptx_format& format, const std::string& key) {
    const char* cur = key.data();
    const char* end = cur + key.size();
    auto dim = [&](bool last) {
        int value;
        auto result = std::from_chars(cur, end, value);
        if (result.ec != std::errc{} || *cur == '0' || value <= 0 ||
            (last ? result.ptr != end : result.ptr == end || *result.ptr != 'x'))
            throw std::runtime_error("Invalid autotuned_shapes key (expected MxKxN): " + key);
        cur = last ? result.ptr : result.ptr + 1;
        return value;
    };
    // ShapeDense and the native API use M,N,K. Manifest keys are in M,K,N order.
    const int m = dim(false), k = dim(false), n = dim(true);
    check_dimensions(format, m, n, k);
    return {m, n, k};
}

Artifact read_artifact(fs::path path, const json* variant, const std::string& target,
                       const Operation& op, int m, int n, int k) {
    if (variant) {
        fs::path filename = variant->at("file").get<std::string>();
        require(filename == filename.filename(), "Expected a local PTX filename");
        path = path.parent_path() / filename;
    }
    require(path.extension() == ".ptx", "Expected manifest JSON or PTX");
    auto src = read_file(path);
    const std::string prefix = "// gemlite_ptx ";
    auto newline = src.find('\n');
    require(src.compare(0, prefix.size(), prefix) == 0 && newline != std::string::npos,
            "Missing GemLite PTX header");
    auto h = json::parse(src.substr(prefix.size(), newline - prefix.size()));
    auto body = std::string_view(src).substr(newline + 1);
    require(h.at("schema") == 1 && h.at("entry") == "gemm_MX_kernel" &&
                h.at("id") == path.stem().string() && supports(h, m, n, k) &&
                h.at("operation") == op.name && h.at("accumulation") == op.format->acc_dtype && h.at("target") == target &&
                body.find(".target " + target) != std::string_view::npos,
            "Incompatible aligned NVFP4 PTX");
    require(h.at("body_sha256") == sha256(body), "PTX body checksum mismatch");
    if (variant) {
        require(h.at("layout") == variant->at("layout") &&
                    h.at("constraints") == variant->at("constraints") &&
                    h.at("body_sha256") == variant->at("body_sha256"),
                "Stale PTX manifest");
    }
    return {std::move(h), std::move(src), newline + 1};
}

constexpr const char* legacy_abi = R"([
    ["a_ptr","*u8"],["b_ptr","*u8"],["c_ptr","*bf16"],["scales_ptr","*fp8e4nv"],
    ["zeros_ptr","*i32"],["scales_a_ptr","*fp8e4nv"],["M","i32"],["N","i32"],
    ["K","i32"],["M_CLOSEST","i32"],["stride_am","i32"],["stride_bn","i32"],
    ["stride_cm","i32"],["stride_meta_a_m","i32"],["stride_meta_g","i32"],
    ["load_scales_as_block","u1"],["meta_scale_norm_ptr","*fp32"],
    ["global_scratch","*u8"],["profile_scratch","*u8"]
])";

enum class Abi { Dense, Tiled, Legacy, LegacyW64 };
struct Contract {
    Abi abi;
    int maps;
    int rows;
    int output_rows;
    int sb_rows;
    int output_cols = 64;  // Legacy TMA exports use a 128-byte BF16 row.
};

Contract validate(const json& h, const glptx_format& f) {
    const auto& launch = h.at("launch");
    const auto& cfg = h.at("constexpr");
    const auto& constraints = h.at("constraints");
    const bool tail = constraints.value("m_tail", false);
    const auto tile = constraints.at("mnk_multiple").get<std::array<int, 3>>();
    require(cfg.at("elements_per_sample") == 8 / f.weight_bits &&
                cfg.at("W_nbits") == f.weight_bits && cfg.at("meta_dtype") == f.scale_dtype &&
                cfg.at("output_dtype") == f.output_dtype && cfg.at("acc_dtype") == f.acc_dtype &&
                cfg.at("stride_ak") == 1 && cfg.at("stride_bk") == 1 && cfg.at("stride_cn") == 1 &&
                cfg.at("stride_meta_a_g") == 1 && cfg.at("stride_meta_n") == 1 &&
                cfg.at("group_size") == f.group_size && !cfg.at("use_5d_scales").get<bool>(),
            "Unexpected NVFP4 data or scale layout");
    const char* grid = tail ? "ceil(M/BM)*(N/BN)" : "(M/BM)*(N/BN)";
    require(launch.at("grid") == grid && launch.at("threads").is_number_integer() &&
                launch.at("threads") > 0 && launch.at("threads") <= INT32_MAX &&
                launch.at("threads").get<int>() % 32 == 0 &&
                launch.at("shared_bytes").is_number_integer() && launch.at("shared_bytes") >= 0 &&
                launch.at("shared_bytes") <= INT32_MAX &&
                cfg.at("BLOCK_SIZE_M") == tile[0] && cfg.at("BLOCK_SIZE_N") == tile[1] &&
                cfg.at("BLOCK_SIZE_K") == tile[2] && cfg.at("EVEN_M") == !tail &&
                cfg.at("EVEN_N") && cfg.at("EVEN_K"), "Invalid PTX launch metadata");
    const bool packed = h.at("layout") == "gemlite_nvfp4_w64_lane4";
    if (launch.value("persistent", false))
        require(launch.contains("abi") && launch.at("scheduler") == "grid_stride",
                "Unexpected persistent PTX scheduler");
    if (!launch.contains("abi")) {
        // Read-only compatibility for Triton baseline exports and v0 bundles.
        static const json base = json::parse(legacy_abi);
        json expect = base;
        if (packed) expect.push_back(json::array({"maps", "tensormap[5]"}));
        require(launch.at("params") == expect && cfg.at("use_tma") == packed, "Invalid legacy ABI");
        bool uses = packed && tile[0] >= 32 && launch.at("threads") >= 128;
        return {packed ? Abi::LegacyW64 : Abi::Legacy, uses ? 5 : 0, tile[0], tile[0], tile[1]/f.group_size};
    }

    require(launch.at("abi") == f.abi && packed, "Unknown dense PTX ABI");
    const auto& maps = launch.at("tensor_maps");
    require(maps.is_array() && cfg.at("use_tma") == !maps.empty(), "Invalid tensor-map metadata");
    json expect = json::array();
    auto ptr = [&](const char* name) { expect.push_back(json::array({name, "ptr"})); };
    if (maps.empty()) {
        ptr("a"); ptr("b"); ptr("c"); ptr("sa");
    } else {
        ptr("b");
    }
    ptr("sb");
    if (f.has_alpha) ptr("alpha");
    for (auto name : {"m", "n", "k"}) expect.push_back(json::array({name, "i32"}));
    if (!maps.empty())
        expect.push_back(json::array({"maps", "tensormap[" + std::to_string(maps.size()) + "]"}));
    require(launch.at("params") == expect, "Unexpected native PTX parameters");
    if (maps.empty()) return {Abi::Dense, 0, 0, 0, 0};
    require(maps.size() == 3 || maps.size() == 4, "Invalid NVFP4 map count");
    for (const auto& item : maps) {
        require(item.is_array() && item.size() == 4 && item.at(1).is_number_integer() &&
                    item.at(2).is_number_integer() && item.at(2) > 0 && item.at(2) <= 256 &&
                    item.at(3).is_number_integer(), "Invalid NVFP4 tensor map");
    }
    auto rows = [&](size_t i, const char* name, int width, int swizzle) {
        const auto& item = maps.at(i);
        require(item.at(0) == name && item.at(1) == width && item.at(3) == swizzle,
                "Invalid NVFP4 tensor map");
        return item.at(2).get<int>();
    };
    int a = rows(0, "a", 64, 64);
    require(rows(1, "sa", 16, 0) == a, "Mismatched scale map");
    const auto& width = maps.back().at(1);
    require(width == 32 || width == 64, "Invalid output tensor map width");
    const int cols = width.get<int>();
    return {Abi::Tiled, int(maps.size()), a, rows(maps.size()-1, "c", cols, 2*cols),
            maps.size() == 4 ? rows(2, "sb", 128, 0) : 0, cols};
}

struct Module;
struct ModuleSlot {
    std::mutex mutex;
    std::weak_ptr<Module> value;
};
struct Module {
    std::shared_ptr<ModuleSlot> slot;
    CUmodule module = nullptr;
    CUfunction fn = nullptr, pack = nullptr;
    CUcontext ctx = nullptr;

    Module(const Artifact& a, CUcontext context, const Contract& contract) : ctx(context) {
        char log[4096]{};
        CUjit_option options[] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
        void* values[] = {log, reinterpret_cast<void*>(sizeof(log))};
        CUresult status = cuModuleLoadDataEx(&module, a.body(), 2, options, values);
        if (status != CUDA_SUCCESS)
            check(status, (std::string("cuModuleLoadDataEx ") + log).c_str());
        try {
            check(cuModuleGetFunction(&fn, module, "gemm_MX_kernel"), "cuModuleGetFunction");
            const auto& launch = a.header.at("launch");
            int max_threads;
            check(cuFuncGetAttribute(&max_threads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn),
                  "max threads");
            require(launch.at("threads") <= max_threads, "Block exceeds function thread limit");
            check(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                     launch.at("shared_bytes").get<int>()), "shared memory");
            size_t offset, size, index = 0;
            auto param = [&](size_t expected, size_t bytes) {
                check(cuFuncGetParamInfo(fn, index++, &offset, &size), "cuFuncGetParamInfo");
                require(size == bytes && offset == expected, "PTX parameter ABI mismatch");
            };
            if (contract.abi == Abi::Legacy || contract.abi == Abi::LegacyW64) {
                for (size_t i = 0; i < 6; ++i) param(i*8, 8);
                for (size_t i = 0; i < 9; ++i) param(48+i*4, 4);
                param(84, 1);
                for (size_t i = 0; i < 3; ++i) param(88+i*8, 8);
                if (contract.abi == Abi::LegacyW64) param(128, 640);
            } else {
                const size_t pointers = contract.abi == Abi::Dense ? 6 : 3;
                for (size_t i = 0; i < pointers; ++i) param(i*8, 8);
                for (size_t i = 0; i < 3; ++i) param(pointers*8+i*4, 4);
                if (contract.maps) param(128, contract.maps * sizeof(CUtensorMap));
            }
            require(cuFuncGetParamInfo(fn, index, &offset, &size) == CUDA_ERROR_INVALID_VALUE,
                    "Extra PTX parameters");
            if (a.header.at("layout") == "gemlite_nvfp4_w64_lane4")
                check(cuModuleGetFunction(&pack, module, "gemlite_pack_nvfp4"), "Missing W64 packer");
        } catch (...) {
            cuModuleUnload(module);
            throw;
        }
    }
    Module(const Module&) = delete;
    ~Module() {
        if (cuCtxPushCurrent(ctx) == CUDA_SUCCESS) {
            cuModuleUnload(module);
            CUcontext popped;
            cuCtxPopCurrent(&popped);
        }
    }
};

std::shared_ptr<Module> cached(const Artifact& a, CUcontext ctx, const Contract& contract) {
    unsigned long long id;
    check(cuCtxGetId(ctx, &id), "cuCtxGetId");
    auto key = std::to_string(id) + ":" + a.header.at("body_sha256").get<std::string>() + ":" +
               a.header.at("launch").dump() + ":" + a.header.at("layout").dump();
    // Only one compilation per live module. Other contexts can JIT independently.
    static std::mutex mutex;
    static std::unordered_map<std::string, std::weak_ptr<ModuleSlot>> cache;
    std::shared_ptr<ModuleSlot> slot;
    {
        std::lock_guard<std::mutex> guard(mutex);
        auto& entry = cache[key];
        slot = entry.lock();
        if (!slot) {
            slot = std::make_shared<ModuleSlot>();
            entry = slot;
            if (cache.size() > 64) {
                for (auto i = cache.begin(); i != cache.end();) {
                    if (i->second.expired()) i = cache.erase(i);
                    else ++i;
                }
            }
        }
    }
    std::lock_guard<std::mutex> guard(slot->mutex);
    if (auto old = slot->value.lock()) return old;
    auto result = std::make_shared<Module>(a, ctx, contract);
    result->slot = slot;
    slot->value = result;
    return result;
}

bool aligned(const glptx_buffers& b) {
    return (bool(b.a) & bool(b.b) & bool(b.a_scales) & bool(b.b_scales) & bool(b.c) & bool(b.alpha)) &&
           ((b.a | b.b | b.a_scales | b.b_scales | b.c | b.alpha) & 15) == 0;
}

template <class F> int setup(F fn) {
    try {
        fn();
        return 0;
    } catch (const std::exception& e) {
        error = e.what();
        return -1;
    }
}
} // namespace

struct Kernel {
    Contract contract;
    std::shared_ptr<Module> module;
    std::string name, layout, operation;
    const glptx_format& format;
    unsigned threads, shared;
    int bm, bn, bucket;
    // Persistent PTX advances its logical tile by %nctaid.x.
    unsigned max_ctas = UINT32_MAX;

    Kernel(const Artifact& a, CUcontext ctx, const Operation& op)
        : contract(validate(a.header, *op.format)), operation(op.name), format(*op.format) {
        const auto& h = a.header;
        layout = h.at("layout").get<std::string>();
        name = h.at("id").get<std::string>();
        if (h.at("launch").value("persistent", false)) {
            CUdevice device;
            int sms;
            check(cuCtxGetDevice(&device), "cuCtxGetDevice");
            check(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device), "SM count");
            max_ctas = sms;
        }
        threads = h.at("launch").at("threads");
        shared = h.at("launch").at("shared_bytes");
        bucket = h.at("launch").contains("abi") ? 0 : h.at("autotune").at("key").at("M_CLOSEST").get<int>();
        const auto& tile = h.at("constraints").at("mnk_multiple");
        bm = tile.at(0);
        bn = tile.at(1);
        module = cached(a, ctx, contract);
    }
};

namespace {
struct Launch {
    CUfunction fn;
    unsigned grid, threads, shared;
    CUresult submit(void** extra, CUstream stream) const {
        return cuLaunchKernel(fn, grid, 1, 1, threads, 1, 1, shared, stream, nullptr, extra);
    }
    CUresult submit(void* data, size_t bytes, CUstream stream) const {
        void* extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, data, CU_LAUNCH_PARAM_BUFFER_SIZE,
                         &bytes, CU_LAUNCH_PARAM_END};
        return submit(extra, stream);
    }
};

struct Scalars {
    CUdeviceptr a, b, c, sa, sb, alpha;
    int m, n, k;
};
static_assert(offsetof(Scalars, k) == 56 && sizeof(CUtensorMap) == 128);
struct TiledScalars {
    CUdeviceptr b, sb, alpha;
    int m, n, k;
};
static_assert(offsetof(TiledScalars, k) == 32);

struct LegacyScalars {
    CUdeviceptr a, b, c, sb, zero, sa;
    int m, n, k, bucket, ak, bk, cn, sak, sbn;
    uint32_t block;
    CUdeviceptr alpha, scratch, profile;
};
static_assert(sizeof(LegacyScalars) == 112);

// Only tiled kernels and the old W64 ABI need the large aligned packet.
struct alignas(128) Packet {
    unsigned char scalar[128];
    CUtensorMap maps[5];
};
static_assert(offsetof(Packet, maps) == 128);

struct Templates {
    // The driver reads the whole packet. Initialize padding once as part
    // of the template, including the gap before the first tensor map.
    Packet initial{};
    Templates(const Contract& cfg, const glptx_format& f, int m, int n, int k) {
        const TiledScalars header{0, 0, 0, m, n, k};
        std::memcpy(initial.scalar, &header, offsetof(TiledScalars, k) + sizeof(int));
        // No memory is accessed during encoding. Every live address is
        // installed through the driver on a private copy before submission.
        auto encode = [&](int i, CUtensorMapDataType type, uint64_t width, uint64_t height,
                          uint32_t cols, uint32_t rows, CUtensorMapSwizzle swizzle) {
            const cuuint64_t dims[] = {width, height};
            const cuuint64_t strides[] = {width * (type == CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 ? 2 : 1)};
            const cuuint32_t box[] = {cols, rows}, steps[] = {1, 1};
            check(cuTensorMapEncodeTiled(&initial.maps[i], type, 2, nullptr, dims, strides, box, steps,
                                        CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
                                        CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE), "cuTensorMapEncodeTiled");
        };
        encode(0, CU_TENSOR_MAP_DATA_TYPE_UINT8, k/(8/f.activation_bits), m, 64, cfg.rows, CU_TENSOR_MAP_SWIZZLE_64B);
        encode(cfg.maps == 5 ? 2 : 1, CU_TENSOR_MAP_DATA_TYPE_UINT8, k/f.group_size, m, 16, cfg.rows,
               CU_TENSOR_MAP_SWIZZLE_NONE);
        if (cfg.sb_rows)
            encode(cfg.maps-2, CU_TENSOR_MAP_DATA_TYPE_UINT8, 128, uint64_t(k/f.group_size)*n/128,
                   128, cfg.sb_rows, CU_TENSOR_MAP_SWIZZLE_NONE);
        encode(cfg.maps-1, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, n, m, cfg.output_cols, cfg.output_rows,
               cfg.output_cols == 32 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B);
    }
};

CUresult replace(CUtensorMap& map, CUdeviceptr ptr) {
    return cuTensorMapReplaceAddress(&map, reinterpret_cast<void*>(ptr));
}
} // namespace

static size_t packet_size(const Contract& cfg) {
    if (cfg.abi == Abi::Dense) return offsetof(Scalars, k) + sizeof(int);
    if (cfg.abi == Abi::Legacy) return sizeof(LegacyScalars);
    return offsetof(Packet, maps) + sizeof(CUtensorMap) * (cfg.abi == Abi::LegacyW64 ? 5 : cfg.maps);
}

struct DenseWarmup;

struct glptx_plan {
    Launch launch;
    ShapeDense shape;
    int bucket_m;
    Contract contract;
    size_t bytes;
    std::shared_ptr<const Kernel> kernel;
    std::shared_ptr<const Templates> maps;
    std::shared_ptr<DenseWarmup> warmup;
    const glptx_plan* resolved() const;

    glptx_plan(std::shared_ptr<const Kernel> kernel, ShapeDense s)
        : launch{kernel->module->fn, s.m == 0 ? 0u : unsigned((1+(s.m-1)/kernel->bm)*(s.n/kernel->bn)),
                 kernel->threads, kernel->shared}, shape(s), bucket_m(s.m), contract(kernel->contract),
          bytes(packet_size(contract)), kernel(std::move(kernel)) {
        launch.grid = std::min(launch.grid, this->kernel->max_ctas);
        if (s.m && contract.maps)
            maps = std::make_shared<Templates>(contract, this->kernel->format, s.m, s.n, s.k);
    }
};

namespace {
// Shared by dense and activation dispatch. Only a miss takes the writer
// lock. A resize publishes a new table and keeps the old readers safe.
template<class Key, class Value>
class ShapeCache {
    struct Slot {
        Key key;
        uint32_t mask;
        std::atomic<Value*> value{nullptr};
    };
    std::unique_ptr<Slot[]> slots;
    std::vector<std::unique_ptr<Slot[]>> retired;
    std::atomic<Slot*> published{nullptr};
    size_t count = 0;

    static void insert(Slot* table, const Key& key, Value* value) {
        const auto mask = table[0].mask;
        auto i = key.hash() & mask;
        while (table[i].value.load(std::memory_order_relaxed)) i = (i+1) & mask;
        table[i].key = key;
        table[i].value.store(value, std::memory_order_release);
    }
public:
    Value* find(const Key& key) const {
        const auto* table = published.load(std::memory_order_acquire);
        if (!table) return nullptr;
        const auto mask = table[0].mask;
        for (auto i = key.hash() & mask; ; i = (i+1) & mask) {
            auto* value = table[i].value.load(std::memory_order_acquire);
            if (!value || table[i].key == key) return value;
        }
    }
    void add(const Key& key, Value* value) {
        if (!slots || 2 * count >= slots[0].mask) {
            const size_t size = slots ? 2 * (size_t(slots[0].mask) + 1) : 32;
            require(size-1 <= UINT32_MAX, "Too many PTX plans");
            auto next = std::make_unique<Slot[]>(size);
            next[0].mask = uint32_t(size-1);
            if (slots) {
                for (size_t i = 0; i < size / 2; ++i)
                    if (auto* v = slots[i].value.load(std::memory_order_relaxed))
                        insert(next.get(), slots[i].key, v);
                retired.emplace_back(std::move(slots));
            }
            slots = std::move(next);
            published.store(slots.get(), std::memory_order_release);
        }
        insert(slots.get(), key, value);
        ++count;
    }
};

// A policy change affects future resolutions only. Existing clients own
// stable handles. Fast may reuse an already measured max result.
template<class Key, class Value>
struct Selections {
    ShapeCache<Key,Value> offline, fast, full;
    Value* find(const Key& key, tune::Mode mode) const {
        if (mode == tune::Mode::Disabled) return offline.find(key);
        auto* best = full.find(key);
        if (mode == tune::Mode::Max || (best && best->resolved())) return best;
        return fast.find(key);
    }
    void add(const Key& key, tune::Mode mode, Value* value) {
        if (mode == tune::Mode::Disabled) offline.add(key, value);
        else if (mode == tune::Mode::Fast) fast.add(key, value);
        else full.add(key, value);
    }
};
} // namespace

// Plans resolved before the first measurement share a winner index.
// Each plan keeps its own grid, tensor maps and true M.
struct DenseWarmup {
    struct Decision {
        std::mutex mutex;
        std::atomic<int> winner{-1};
    };
    std::shared_ptr<Decision> decision;
    std::shared_ptr<tune::Tuner> tuner;
    tune::Mode mode;
    std::vector<glptx_plan> candidates;

    const glptx_plan* measure(int bucket_m, const glptx_buffers& b, CUstream stream);
};

const glptx_plan* glptx_plan::resolved() const {
    if (!warmup) return this;
    const int i = warmup->decision->winner.load(std::memory_order_acquire);
    return i < 0 ? nullptr : &warmup->candidates[i];
}

struct glptx_dispatch {
    // Hot lookups always return a plan for the actual shape.
    Selections<ShapeDense, const glptx_plan> selected, representatives;
    tune::Buckets buckets;
    std::mutex mutex;
    std::deque<glptx_plan> plans;
    fs::path path;
    CUcontext ctx;
    std::string target;
    Operation op;
    Manifest source;
    const json* profile = nullptr;
    int sms = 0;
    std::string gpu;
    fs::path quant_dir;
    json quant_manifest;
    const json* quant_profile = nullptr;
    std::unordered_map<ShapeDense, const json*, ShapeDenseHash> exact;
    std::shared_ptr<tune::Options> options;
    std::shared_ptr<tune::Tuner> tuner;
    std::unordered_map<const json*, std::shared_ptr<const Kernel>> kernels;

    std::shared_ptr<const Kernel> load_kernel(const json* v, ShapeDense s) {
        auto& kernel = kernels[v];
        if (!kernel || !v) {
            auto a = read_artifact(path, v, target, op, s.m, s.n, s.k);
            kernel = std::make_shared<Kernel>(a, ctx, op);
        }
        return kernel;
    }
    bool use_fast(const json& item, int m) const {
        if (!profile || !profile->contains("fast_m_ranges")) return true;
        const auto& ranges = profile->at("fast_m_ranges");
        require(ranges.is_object(), "Invalid fast tuning ranges");
        auto it = ranges.find(item.at("file").get_ref<const std::string&>());
        return it == ranges.end() || in_range(*it, m);
    }

    explicit glptx_dispatch(const char* filename, const char* requested = nullptr, const char* mode = nullptr)
        : path(fs::absolute(filename)), options(std::make_shared<tune::Options>(tune::mode(mode))),
          tuner(std::make_shared<tune::Tuner>(options)) {
        CUdevice device;
        check(cuCtxGetCurrent(&ctx), "cuCtxGetCurrent");
        require(ctx != nullptr, "Load PTX with a current CUDA context");
        check(cuCtxGetDevice(&device), "cuCtxGetDevice");
        // Snapshot CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE once for both tuners.
        options->set_device(device);
        int major, minor;
        check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device), "major");
        check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device), "minor");
        target = "sm_" + std::to_string(major) + std::to_string(minor) + "a";
        if (path.extension() == ".ptx") {
            const auto text = read_file(path);
            require(text.compare(0, 15, "// gemlite_ptx ") == 0, "Missing GemLite PTX header");
            auto h = json::parse(text.substr(15, text.find('\n') - 15));
            op.name = h.at("operation").get<std::string>();
            require(!requested || op.name == requested, "Incompatible direct PTX operation");
            const auto& launch = h.at("launch");
            require(launch.contains("abi") || op.name == legacy_operation, "Unknown legacy PTX operation");
            op.format = &format_by_abi(launch.value("abi", formats[0].abi));
            return;
        }
        require(path.extension() == ".json", "Expected manifest JSON or PTX");
        check(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device), "SM count");
        char name[256]{};
        check(cuDeviceGetName(name, sizeof(name), device), "cuDeviceGetName");
        gpu = name;
        source.load(read_file(path));
        auto& manifest = source.data;
        if (manifest.value("kernel_type", "") == "activation_quant") {
            quant_dir = path.parent_path();
            select_quantizer(manifest, requested);
            require(quant_profile, "No compatible activation quantization profile");
            return;
        }
        op.select(manifest, requested);
        buckets.load(manifest);
        auto& variants = manifest.at("variants");
        require(variants.is_array(), "Invalid PTX variants");
        variants.erase(std::remove_if(variants.begin(), variants.end(),
                       [&](const json& v){ return v.at("target") != target || v.at("operation") != op.name; }), variants.end());
        profile = dispatch_profile(manifest, op, sms, gpu, target);
        const auto& spec = manifest.contains("operations") ? manifest.at("operations").at(op.name) : manifest;
        if (spec.contains("activation_bundle")) {
            const auto& bundle = spec.at("activation_bundle").get_ref<const std::string&>();
            require(!bundle.empty() && bundle.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") ==
                    std::string::npos, "Expected a sibling activation bundle name");
            quant_dir = path.parent_path().parent_path() / bundle;
            // Dense-only installations can run with prequantized inputs.
            if (fs::exists(quant_dir)) {
                quant_manifest = json::parse(read_file(quant_dir / "manifest.json"));
                require(quant_manifest.at("schema") == 1 && quant_manifest.at("kernel_type") == "activation_quant",
                        "Invalid activation bundle manifest");
                select_quantizer(quant_manifest);
            }
        } else if (manifest.contains("dispatch_profiles")) {
            // Earlier schema-1 manifests embedded the activation profile.
            quant_dir = path.parent_path() / "activation";
            select_quantizer(manifest, "fp16_bf16_to_nvfp4");
        }
        if (!profile || !profile->contains("autotuned_shapes")) return;
        const auto& winners = profile->at("autotuned_shapes");
        require(winners.is_object(), "Expected an autotuned_shapes object");
        exact.reserve(winners.size());
        for (auto it = winners.begin(); it != winners.end(); ++it) {
            const auto s = parse_dense_shape(*op.format, it.key());
            const auto* v = candidate(manifest, it.value(), s.m, s.n, s.k);
            require(v, "Unknown or incompatible autotuned_shapes target for " + it.key());
            exact.try_emplace(s, v);
        }
    }

    void select_quantizer(const json& doc, const char* requested = nullptr) {
        const std::string name = requested ? std::string(requested) : doc.at("default_operation").get<std::string>();
        const auto& profiles = doc.at("dispatch_profiles");
        require(profiles.is_array(), "Invalid activation profiles");
        for (const auto& row : profiles) {
            if (row.value("kernel_type", "") != "activation_quant" || row.value("operation", "") != name ||
                (op.format && row.value("for_operation", legacy_operation) != op.name) ||
                row.at("target") != target || row.at("gpu") != gpu || row.at("sm_count") != sms) continue;
            require(!quant_profile, "Ambiguous activation quantization profile");
            quant_profile = &row;
        }
    }

    ShapeDense tuning_key(ShapeDense s) const {
        const int upper = buckets(s.m);
        // The offline pilot also computes an int32 grid for the upper bound.
        if (upper == s.m || int64_t(upper) * std::max(s.n, s.k) > INT32_MAX) return s;
        // A fixed-M or full-tile kernel may be legal at only one of these
        // sizes. Keep those candidate sets separate in both directions.
        for (const auto& v : source.data.at("variants")) {
            if (accepts_layout(source.data, v) &&
                    supports(v, s.m, s.n, s.k) != supports(v, upper, s.n, s.k))
                return s;
        }
        return {upper, s.n, s.k};
    }

    std::shared_ptr<DenseWarmup> shortlist(ShapeDense s, ShapeDense key, tune::Mode mode,
                                           const glptx_plan* representative) {
        auto warmup = std::make_shared<DenseWarmup>();
        warmup->tuner = tuner;
        warmup->mode = mode;
        if (representative) {
            const auto& prior = *representative->warmup;
            warmup->decision = prior.decision;
            warmup->candidates.reserve(prior.candidates.size());
            for (const auto& plan : prior.candidates)
                warmup->candidates.emplace_back(plan.kernel, s);
            return warmup;
        }
        warmup->decision = std::make_shared<DenseWarmup::Decision>();
        std::vector<const json*> items;
        for (const auto& item : source.data.at("variants"))
            if (accepts_layout(source.data, item) && supports(item, s.m, s.n, s.k))
                items.push_back(&item);
        require(!items.empty(), "No compatible full tile in manifest");
        if (mode == tune::Mode::Fast) {
            auto end = std::stable_partition(items.begin(), items.end(),
                [&](const json* item) { return use_fast(*item, key.m); });
            if (end != items.begin()) items.erase(end, items.end());
        }
        // A missing or pruned offline hint must never exclude a candidate.
        const auto* preferred = select_variant(source, profile, sms, gpu, key.m, key.n, key.k, false);
        auto pilot = std::find(items.begin(), items.end(), preferred);
        if (pilot != items.end()) std::iter_swap(items.begin(), pilot);
        warmup->candidates.reserve(items.size());
        for (auto* v : items) {
            require(v->at("layout") == items.front()->at("layout"), "Mixed PTX layouts require weight_layout");
            warmup->candidates.emplace_back(load_kernel(v, s), s);
        }
        return warmup;
    }

    const glptx_plan* prepare(ShapeDense s) {
        require(op.format, "Expected a dense PTX manifest");
        std::lock_guard<std::mutex> guard(mutex);
        const auto mode = options->policy.load();
        if (auto* p = selected.find(s, mode)) return p;
        check_dimensions(*op.format, s.m, s.n, s.k);
        CUcontext current;
        check(cuCtxGetCurrent(&current), "cuCtxGetCurrent");
        require(ctx == current, "PTX dispatch requires its original CUDA context");

        auto key = s;
        if (source.data.is_null()) {
            plans.emplace_back(load_kernel(nullptr, s), s);
        } else if (!s.m) {
            const auto& v = select_packer(source.data, gpu, s.n, s.k, profile || mode != tune::Mode::Disabled);
            plans.emplace_back(load_kernel(&v, s), s);
        } else if (auto it = exact.find(s); it != exact.end()) {
            plans.emplace_back(load_kernel(it->second, s), s);
        } else if (mode == tune::Mode::Disabled) {
            const auto* v = select_variant(source, profile, sms, gpu, s.m, s.n, s.k, true);
            plans.emplace_back(load_kernel(v, s), s);
        } else {
            key = tuning_key(s);
            if (auto hit = exact.find(key); hit != exact.end()) {
                plans.emplace_back(load_kernel(hit->second, s), s);
            } else {
                auto* prior = representatives.find(key, mode);
                auto* winner = prior ? prior->resolved() : nullptr;
                if (winner) {
                    plans.emplace_back(winner->kernel, s);
                } else {
                    auto warmup = shortlist(s, key, mode, prior);
                    plans.push_back(warmup->candidates.front());
                    plans.back().warmup = std::move(warmup);
                    if (!prior) representatives.add(key, mode, &plans.back());
                }
            }
        }
        plans.back().bucket_m = key.m;
        selected.add(s, mode, &plans.back());
        return &plans.back();
    }
};

namespace {
Scalars scalars(const glptx_plan& p, const glptx_buffers& b) {
    auto s = p.shape;
    return {b.a, b.b, b.c, b.a_scales, b.b_scales, b.alpha, s.m, s.n, s.k};
}

[[gnu::always_inline]] inline CUresult fill_packet(const glptx_plan& p, const glptx_buffers& b,
                                                    Packet& buf, bool fixed_weights) {
    const auto& cfg = p.contract;
    if (cfg.abi == Abi::Tiled) {
        // Both native sizes were validated at load. Constant lengths let
        // the compiler lower the copy directly, including initialized padding.
        if (cfg.maps == 3)
            std::memcpy(&buf, &p.maps->initial, offsetof(Packet, maps) + 3*sizeof(CUtensorMap));
        else
            std::memcpy(&buf, &p.maps->initial, offsetof(Packet, maps) + 4*sizeof(CUtensorMap));
        const CUdeviceptr ptrs[] = {b.b, b.b_scales, b.alpha};
        std::memcpy(buf.scalar, ptrs, sizeof(ptrs));
    } else {
        auto s = p.shape;
        LegacyScalars data{b.a,b.b,b.c,b.b_scales,0,b.a_scales,s.m,s.n,s.k,p.kernel->bucket,
                           s.k/2,s.k/2,s.n,s.k/16,s.n,1,b.alpha,0,0};
        if (cfg.maps) std::memcpy(&buf, &p.maps->initial, sizeof(Packet));
        else if (cfg.abi == Abi::LegacyW64) std::memset(&buf, 0, sizeof(buf));
        std::memcpy(buf.scalar, &data, sizeof(data));
        if (!cfg.maps) return CUDA_SUCCESS;
    }
    CUresult status = replace(buf.maps[0], b.a);
    if (status != CUDA_SUCCESS) return status;
    status = replace(buf.maps[cfg.maps == 5 ? 2 : 1], b.a_scales);
    if (status != CUDA_SUCCESS) return status;
    if (cfg.sb_rows && !fixed_weights) {
        status = replace(buf.maps[cfg.maps-2], b.b_scales);
        if (status != CUDA_SUCCESS) return status;
    }
    return replace(buf.maps[cfg.maps-1], b.c);
}

// Keep the aligned stack frame entirely out of the scalar path.
[[gnu::noinline]] CUresult submit_maps(const glptx_plan& p, const glptx_buffers& b,
                                       CUstream stream, bool fixed_weights) {
    Packet buf;
    auto status = fill_packet(p, b, buf, fixed_weights);
    if (status != CUDA_SUCCESS) return status;
    return p.launch.submit(&buf, p.bytes, stream);
}

CUresult submit(const glptx_plan& p, const glptx_buffers& b, CUstream stream, bool fixed_weights) {
    if (p.contract.abi != Abi::Dense)
        return submit_maps(p, b, stream, fixed_weights);
    auto data = scalars(p, b);
    return p.launch.submit(&data, p.bytes, stream);
}
} // namespace

const glptx_plan* DenseWarmup::measure(int bucket_m, const glptx_buffers& b, CUstream stream) {
    std::lock_guard<std::mutex> guard(decision->mutex);
    const int i = decision->winner.load(std::memory_order_relaxed);
    if (i >= 0) return &candidates[i];
    tune::require_uncaptured(stream);
    CUcontext ctx;
    check(cuCtxGetCurrent(&ctx), "cuCtxGetCurrent");
    const auto& first = candidates.front();
    require(ctx == first.kernel->module->ctx, "PTX tuning requires the plan's CUDA context");
    std::vector<std::string> files;
    for (const auto& plan : candidates) files.push_back(plan.kernel->name + ".ptx");
    const auto shape = first.shape;
    const auto& fmt = first.kernel->format;
    const size_t mk = size_t(shape.m)*shape.k, nk = size_t(shape.n)*shape.k;
    // The dense ABI uses byte scales and BF16 output. Only B and its
    // scales rotate. Keep all operation-specific sizes out of the tuner.
    const size_t a_bytes = mk * fmt.activation_bits / 8;
    const size_t sa_bytes = mk / fmt.group_size;
    const size_t c_bytes = size_t(shape.m) * shape.n * sizeof(uint16_t);
    tune::Inputs inputs{b.b, nk * fmt.weight_bits / 8, b.b_scales, nk / fmt.group_size,
                        a_bytes + sa_bytes + c_bytes};
    const ShapeDense key{bucket_m, shape.n, shape.k};
    const auto best = tuner->measure(key, shape.m, files, mode, stream, inputs, 0,
        [&](size_t i, CUstream capture, CUdeviceptr weight, CUdeviceptr scales) {
            auto args = b;
            args.b = weight;
            args.b_scales = scales;
            return submit(candidates[i], args, capture, false);
        },
        [&](const tune::CacheReader& reader, CUstream st) {
            // Model freshly quantized activations without timing quantization.
            reader.read(b.a, a_bytes, st);
            reader.read(b.a_scales, sa_bytes, st);
        });
    decision->winner.store(int(best), std::memory_order_release);
    return &candidates[best];
}

namespace {
template<class F> CUresult launch_checked(F fn) {
    try {
        return fn();
    } catch (const std::exception& ex) {
        error = ex.what();
        return CUDA_ERROR_UNKNOWN;
    }
}

const glptx_plan& require_ready(const glptx_plan& plan) {
    auto* ready = plan.resolved();
    require(ready, "Warm up this shape with glptx_gemm_prepared or plan(...) before binding");
    return *ready;
}
} // namespace

struct glptx_call {
    Launch launch;
    size_t bytes;
    // The driver expects mutable pointers into this immovable launch packet.
    mutable void* extra[5];
    Scalars small;
    std::unique_ptr<Packet> packet;
    std::shared_ptr<Module> lifetime;

    glptx_call(const glptx_plan& p, const glptx_buffers& b)
        : launch(p.launch), bytes(p.bytes),
          extra{CU_LAUNCH_PARAM_BUFFER_POINTER, &small, CU_LAUNCH_PARAM_BUFFER_SIZE,
                &bytes, CU_LAUNCH_PARAM_END}, lifetime(p.kernel->module) {
        if (p.contract.abi == Abi::Dense) {
            small = scalars(p, b);
        } else {
            packet = std::make_unique<Packet>();
            check(fill_packet(p, b, *packet, false), "binding tensor maps");
            extra[1] = packet.get();
        }
    }
    glptx_call(const glptx_call&) = delete;
    CUresult submit(CUstream stream) const { return launch.submit(extra, stream); }
};

struct glptx_weights {
    glptx_plan plan;
    CUdeviceptr b, sb;
    glptx_weights(const glptx_plan& p, CUdeviceptr data, CUdeviceptr scales)
        : plan(p), b(data), sb(scales) {
        const auto& cfg = p.contract;
        if (cfg.sb_rows) {
            auto maps = std::make_shared<Templates>(*p.maps);
            check(replace(maps->initial.maps[cfg.maps-2], sb), "binding weight scales");
            plan.maps = std::move(maps);
        }
    }
};

int glptx_bind_weights(const glptx_plan* p, CUdeviceptr b, CUdeviceptr sb, glptx_weights** out) {
    return setup([&] {
        require(p && p->launch.grid && out && b && sb && ((b | sb) & 15) == 0,
                "Expected prepared aligned NVFP4 weights");
        *out = new glptx_weights(require_ready(*p), b, sb);
    });
}
void glptx_unbind_weights(glptx_weights* w) { delete w; }

CUresult glptx_launch_weights(const glptx_weights* w, CUdeviceptr a, CUdeviceptr sa,
                               CUdeviceptr alpha, CUdeviceptr c, CUstream stream) {
    if (!w || !(bool(a) & bool(sa) & bool(alpha) & bool(c)) || ((a | sa | alpha | c) & 15))
        return CUDA_ERROR_INVALID_VALUE;
    glptx_buffers buffers{a,w->b,sa,w->sb,alpha,c};
    return submit(w->plan, buffers, stream, true);
}

const char* glptx_error() { return error.c_str(); }
const char* glptx_id(const glptx_plan* plan) {
    plan = plan->resolved();
    return plan ? plan->kernel->name.c_str() : "";
}

int glptx_bucket_m(const glptx_plan* plan) { return plan->bucket_m; }
const glptx_format* glptx_plan_format(const glptx_plan* plan) { return &plan->kernel->format; }
const char* glptx_plan_operation(const glptx_plan* plan) { return plan->kernel->operation.c_str(); }

int glptx_open(const char* path, glptx_dispatch** dispatch) {
    return glptx_open_tuned(path, nullptr, nullptr, dispatch);
}
int glptx_open_operation(const char* path, const char* operation, glptx_dispatch** dispatch) {
    return glptx_open_tuned(path, operation, nullptr, dispatch);
}
int glptx_open_tuned(const char* path, const char* operation, const char* mode, glptx_dispatch** dispatch) {
    return setup([&] {
        require(path && dispatch, "Missing path or dispatch");
        *dispatch = new glptx_dispatch(path, operation, mode);
    });
}

int glptx_set_autotune(glptx_dispatch* d, const char* mode) {
    return setup([&] {
        require(d, "Missing PTX dispatch");
        d->options->policy.store(tune::mode(mode));
    });
}
int glptx_set_allocator(glptx_dispatch* d, glptx_alloc_fn alloc, glptx_free_fn release) {
    return setup([&] {
        require(d && alloc && release, "Missing PTX allocator callbacks");
        d->options->alloc = alloc;
        d->options->release = release;
    });
}

[[gnu::cold, gnu::noinline]] static const glptx_plan* resolve_cold(
        glptx_dispatch* dispatch, int m, int n, int k) {
    const glptx_plan* result = nullptr;
    setup([&] {
        require(dispatch != nullptr, "Missing PTX dispatch");
        result = dispatch->prepare({m,n,k});
    });
    return result;
}

const glptx_plan* glptx_resolve(glptx_dispatch* dispatch, int m, int n, int k) {
    if (dispatch) {
        if (auto* p = dispatch->selected.find({m,n,k}, dispatch->options->policy.load())) return p;
    }
    return resolve_cold(dispatch, m, n, k);
}

void glptx_close(glptx_dispatch* dispatch) { delete dispatch; }

int glptx_load(const char* path, int m, int n, int k, glptx_plan** plan) {
    return setup([&] {
        require(path && plan && m > 0, "Expected a path, plan and positive M");
        *plan = new glptx_plan(*glptx_dispatch(path).prepare({m, n, k}));
    });
}
int glptx_load_packer(const char* path, int n, int k, glptx_plan** plan) {
    return setup([&] {
        require(path && plan, "Missing path or plan");
        *plan = new glptx_plan(*glptx_dispatch(path).prepare({0, n, k}));
    });
}
const char* glptx_layout(const glptx_plan* plan) { return plan->kernel->layout.c_str(); }
void glptx_release(glptx_plan* plan) { delete plan; }

int glptx_requires_pack(const glptx_plan* plan) {
    return plan && plan->kernel->module->pack != nullptr;
}

CUresult glptx_pack_weights(const glptx_plan* plan, CUdeviceptr b, CUdeviceptr sb, CUdeviceptr w64,
                           CUdeviceptr scales, CUstream stream) {
    if (!glptx_requires_pack(plan) || !b || !sb || !w64 || !scales ||
        ((b | sb | w64 | scales) & 15) || b == w64 || sb == scales || w64 == scales ||
        b == scales || sb == w64)
        return CUDA_ERROR_INVALID_VALUE;
    int n = plan->shape.n, k = plan->shape.k;
    void* params[] = {&b, &sb, &w64, &scales, &n, &k};
    return cuLaunchKernel(plan->kernel->module->pack, n / 64, k / 128, 1, 256, 1, 1, 0, stream, params, nullptr);
}

// Keep pre-existing clients from silently submitting row-major data to a W64 module.
int glptx_bind(const glptx_plan* plan, const glptx_buffers* b, glptx_call** call) {
    if (glptx_requires_pack(plan)) {
        error = "Use glptx_pack_weights and glptx_bind_prepared for W64";
        return -1;
    }
    return glptx_bind_prepared(plan, b, call);
}

int glptx_bind_prepared(const glptx_plan* plan, const glptx_buffers* b, glptx_call** call) {
    return setup([&] {
        require(plan && plan->launch.grid && call && b && aligned(*b), "Expected non-null, aligned NVFP4 buffers");
        *call = new glptx_call(require_ready(*plan), *b);
    });
}
void glptx_unbind(glptx_call* call) { delete call; }

CUresult glptx_launch(const glptx_call* call, CUstream stream) {
    return call->submit(stream);
}

CUresult glptx_gemm(const glptx_plan* plan, const glptx_buffers* b, CUstream stream) {
    if (glptx_requires_pack(plan))
        return CUDA_ERROR_INVALID_VALUE;
    return glptx_gemm_prepared(plan, b, stream);
}

CUresult glptx_gemm_prepared(const glptx_plan* plan, const glptx_buffers* b, CUstream stream) {
    if (!plan || !plan->launch.grid || !b || !aligned(*b))
        return CUDA_ERROR_INVALID_VALUE;
    if (auto* p = plan->resolved()) return submit(*p, *b, stream, false);
    return launch_checked([&] {
        auto* p = plan->warmup->measure(plan->bucket_m, *b, stream);
        return submit(*p, *b, stream, false);
    });
}

namespace {
struct ShapeActivationQuant {
    int m, stride, k;
    bool valid(int mode) const {
        const int divisor = (mode & 7) >= 5 ? 2 : 1;
        return m > 0 && stride > 0 && stride % divisor == 0 && k >= stride / divisor &&
               k % 16 == 0 && (int64_t(m) + 15) * k <= INT32_MAX;
    }
};

} // namespace

// Named entries select the generated GemLite fragment once at setup.
// The grid dimensions remain runtime values for all input widths.
struct QuantEntries {
    CUfunction pack = nullptr, amax = nullptr, decode = nullptr, wide = nullptr;
    CUfunction flat = nullptr, max8 = nullptr;
};

static bool fused_v2(int m, int stride, int k, int mode, CUdeviceptr x, CUdeviceptr out) {
    if (m <= 0 || k <= 0 || mode < 0 || mode > 15 || (x & 15) || (out & 3)) return false;
    const int activation = mode & 7;
    const int64_t width = (activation >= 5 ? 2LL : 1LL) * k;
    const int limit = activation == 0 || activation == 5 ? 32768 : 8192;
    return stride == width && int64_t(m)*k <= limit;
}

static CUresult run_generated(const QuantEntries& f, unsigned max_blocks, unsigned cta,
                              unsigned decode_vectors, ShapeActivationQuant s,
                              int mode, bool dynamic, CUdeviceptr x, CUdeviceptr out, CUdeviceptr scales,
                              CUdeviceptr meta, CUdeviceptr scratch, CUdeviceptr weight, CUstream stream) {
    if (out & 3) return CUDA_ERROR_INVALID_VALUE;
    int m = s.m, stride = s.stride, k = s.k;
    if (dynamic && fused_v2(m, stride, k, mode, x, out)) {
        void* args[] = {&x, &out, &scales, &meta, &weight, &m, &stride, &k};
        const unsigned per_warp = m*k <= 8192 ? decode_vectors*256 : 256;
        unsigned threads = std::min(1024u, (unsigned(m)*k+per_warp-1)/per_warp*32);
        return cuLaunchKernel(m*k <= 8192 ? f.decode : f.wide, 1,1,1,threads,1,1,128,stream,args,nullptr);
    }
    bool flat = f.flat && stride == k && !(x & 15);
    const unsigned reduce_threads = cta ? cta : 256;
    const unsigned span = reduce_threads * 8;
    const unsigned columns = (unsigned(k) + span-1) / span;
    const unsigned rows = std::min(65535u, unsigned(m));
    if (dynamic) {
        if (!scratch) return CUDA_ERROR_INVALID_VALUE;
        auto status = cuMemsetD32Async(scratch, 0, 1, stream);
        if (status != CUDA_SUCCESS) return status;
        unsigned gx = flat ? std::min(max_blocks, (unsigned(m)*k+span-1)/span) : columns;
        unsigned gy = flat ? 1 : std::min(rows, std::max(1u,max_blocks/columns));
        void* args[] = {&x, &scratch, &m, &stride, &k};
        status = cuLaunchKernel(flat ? f.max8 : f.amax, gx,gy,1,reduce_threads,1,1,128,stream,args,nullptr);
        if (status != CUDA_SUCCESS) return status;
    }
    // Spread small grids over more SMs. Each lane handles eight values.
    const unsigned threads = cta ? cta : (unsigned(m)*k <= 524288 ? 64 : 256);
    const unsigned padded = (unsigned(m)+15)&~15u;
    const unsigned width = threads * 8;
    const unsigned gx = ((flat ? padded : 1)*k + width-1) / width;
    const unsigned gy = flat ? 1 : std::min(65535u, padded);
    void* args[] = {&x, &out, &scales, &meta, &scratch, &weight, &m, &stride, &k};
    return cuLaunchKernel(flat ? f.flat : f.pack, gx,gy,1,threads,1,1,0,stream,args,nullptr);
}

struct QuantKernel {
    // Quantizer choices enter the index only after selection.
    const QuantKernel* resolved() const { return this; }
    CUmodule module = nullptr;
    CUcontext ctx;
    CUfunction reduce = nullptr, pack = nullptr, decode = nullptr;
    std::array<QuantEntries,16> modes{};
    bool generated;
    unsigned max_blocks;
    unsigned threads, decode_vectors;
    std::string file, checksum;
    fs::path path;
    std::once_flag once;
    std::atomic<bool> loaded{false};
    QuantKernel(const glptx_dispatch& d, const json& row, const json& variant)
        : ctx(d.ctx), max_blocks(d.sms*4), threads(variant.value("threads", 0u)),
          decode_vectors(variant.value("decode_vectors", 1u)), file(variant.at("file")) {
        fs::path filename = file;
        generated = row.at("abi") == "activation_nvfp4_v2";
        require((threads == 0 || (threads <= 256 && threads % 32 == 0)) &&
                (decode_vectors == 1 || decode_vectors == 2), "Invalid activation launch parameters");
        require(filename == filename.filename() && filename.extension() == ".ptx" &&
                (generated || row.at("abi") == "activation_nvfp4_v1"), "Invalid quantization ABI or path");
        path = d.quant_dir / filename;
        checksum = variant.at("body_sha256").get<std::string>();
    }
    void ensure(CUstream stream) {
        if (loaded.load(std::memory_order_acquire)) return;
        CUstreamCaptureStatus capture;
        check(cuStreamIsCapturing(stream, &capture), "quantizer capture");
        require(capture == CU_STREAM_CAPTURE_STATUS_NONE, "Warm up this activation PTX before CUDA capture");
        std::call_once(once, [&] {
            load_module();
            loaded.store(true, std::memory_order_release);
        });
    }
    void load_module() {
        auto text = read_file(path);
        require(sha256(text) == checksum, "Quantizer checksum mismatch");
        CUcontext current;
        check(cuCtxGetCurrent(&current), "cuCtxGetCurrent");
        require(current == ctx, "Quantizer requires its dispatch context");
        check(cuModuleLoadData(&module, text.c_str()), "load activation quantizer");
        try {
            auto load = [&](const std::string& name, size_t pointers, size_t dims) {
                CUfunction f;
                check(cuModuleGetFunction(&f, module, name.c_str()), name.c_str());
                size_t offset, size;
                for (size_t i = 0; i < pointers + dims; ++i) {
                    check(cuFuncGetParamInfo(f, i, &offset, &size), "quantization parameter");
                    require(size == (i < pointers ? 8U : 4U), "Bad quantization parameter");
                }
                require(cuFuncGetParamInfo(f, pointers+dims, &offset, &size) == CUDA_ERROR_INVALID_VALUE,
                        "Extra quantization parameter");
                return f;
            };
            if (generated) {
                for (size_t i = 0; i < modes.size(); ++i) {
                    auto& f = modes[i];
                    auto suffix = "_" + std::to_string(i);
                    f.amax = load("nvfp4_amax" + suffix, 2, 3);
                    f.pack = load("nvfp4_pack" + suffix, 6, 3);
                    f.decode = load("nvfp4_decode" + suffix, 5, 3);
                    if (i % 8 == 0 || i % 8 == 5)
                        f.wide = load("nvfp4_wide" + suffix, 5, 3);
                    if (i % 8 == 0) {
                        f.flat = load("nvfp4_flat" + suffix, 6, 3);
                        f.max8 = load("nvfp4_max8" + suffix, 2, 3);
                    }
                }
            } else {
                reduce = load("nvfp4_amax", 2, 4);
                pack = load("nvfp4_pack", 5, 4);
                decode = load("nvfp4_decode", 4, 4);
            }
        } catch (...) {
            cuModuleUnload(module);
            module = nullptr;
            throw;
        }
    }
    ~QuantKernel() {
        if (module && cuCtxPushCurrent(ctx) == CUDA_SUCCESS) {
            cuModuleUnload(module);
            CUcontext popped;
            cuCtxPopCurrent(&popped);
        }
    }
};

namespace {
struct ActivationKey {
    int m, stride, k, mode, dynamic, weight, aligned;
    bool operator==(const ActivationKey& b) const {
        return m == b.m && stride == b.stride && k == b.k && mode == b.mode &&
               dynamic == b.dynamic && weight == b.weight && aligned == b.aligned;
    }
    size_t hash() const {
        return (ShapeDenseHash{}({m,stride,k}) ^ (mode*7+dynamic*13+weight*31+aligned));
    }
    std::string str() const {
        return std::to_string(m)+"x"+std::to_string(stride)+"x"+std::to_string(k)+"x"+
               std::to_string(mode)+"x"+std::to_string(dynamic)+"x"+std::to_string(weight)+"x"+
               std::to_string(aligned);
    }
    static ActivationKey parse(const std::string& key) {
        ActivationKey r{};
        const char *p = key.data(), *end = p+key.size();
        for (int* value : {&r.m,&r.stride,&r.k,&r.mode,&r.dynamic,&r.weight,&r.aligned}) {
            auto part = std::from_chars(p, end, *value);
            require(part.ec == std::errc{} && *value >= 0, "Invalid activation autotuned_shapes key");
            p = part.ptr;
            if (p != end && *p == 'x') ++p;
        }
        require(r.str() == key && r.mode < 16 && r.dynamic <= 1 && r.weight <= r.dynamic &&
                r.aligned <= 1 && ShapeActivationQuant{r.m,r.stride,r.k}.valid(r.mode),
                "Invalid activation autotuned_shapes key: " + key);
        return r;
    }
};
} // namespace

struct glptx_quant {
    std::vector<std::unique_ptr<QuantKernel>> kernels;
    QuantKernel* primary = nullptr;
    bool generated = false;
    mutable tune::Tuner tuner;
    tune::Buckets buckets;
    bool split_at_l2 = false;
    mutable Selections<ActivationKey, QuantKernel> selected;
    mutable std::mutex writer;

    glptx_quant(const glptx_dispatch& d, const json& row) : tuner(d.options) {
        const auto& doc = d.quant_manifest.is_null() ? d.source.data : d.quant_manifest;
        if (!d.quant_manifest.is_null() || doc.value("kernel_type", "") == "activation_quant") {
            buckets.load(doc);
            split_at_l2 = doc.value("split_at_l2", false);
        }
        if (row.contains("file")) {
            kernels.emplace_back(std::make_unique<QuantKernel>(d,row,row));
            primary = kernels.front().get();
        } else {
            const auto& variants = doc.at("variants");
            require(variants.is_array() && !variants.empty(), "Missing activation variants");
            for (const auto& v : variants) {
                if (v.contains("operation") && v.at("operation") != row.at("operation")) continue;
                if (v.contains("target") && v.at("target") != d.target) continue;
                for (const auto& k : kernels) require(k->file != v.at("file"), "Duplicate activation variant");
                kernels.emplace_back(std::make_unique<QuantKernel>(d,row,v));
                if (v.at("file") == row.at("default_file")) primary = kernels.back().get();
            }
            require(primary, "Invalid activation default_file");
        }
        generated = primary->generated;
        if (!generated) primary->ensure(nullptr);
        if (row.contains("autotuned_shapes")) {
            const auto& exact = row.at("autotuned_shapes");
            require(exact.is_object(), "Expected activation autotuned_shapes object");
            for (auto it=exact.begin(); it!=exact.end(); ++it) {
                auto key = ActivationKey::parse(it.key());
                auto variant = std::find_if(kernels.begin(), kernels.end(),
                    [&](const auto& v){ return v->file == it.value(); });
                require(variant != kernels.end(), "Unknown activation autotuned_shapes target");
                // A full result also satisfies fast mode.
                selected.add(key, tune::Mode::Disabled, variant->get());
                selected.add(key, tune::Mode::Max, variant->get());
            }
        }
    }

    template<class Launch>
    QuantKernel* resolve(const ActivationKey& key, CUstream stream, CUdeviceptr x, Launch launch) const {
        const auto mode = tuner.options->policy.load();
        // Preserve explicit entries even when they are inside an interval.
        if (auto* hit = selected.find(key, mode)) return hit;
        if (mode == tune::Mode::Disabled) return primary;
        auto group = key;
        group.m = buckets(key.m);
        // Dynamic scaling rereads X after amax. A second static pack
        // also needs room for the packed output and scales.
        const size_t input_row = size_t(key.stride) * sizeof(uint16_t);
        const size_t output_row = key.k/2 + key.k/16;
        if (split_at_l2 && group.m != key.m) {
            const auto row_bytes = input_row + (key.dynamic ? 0 : output_row);
            const int last_fit = (tuner.options->l2_bytes - 1) / row_bytes;
            group.m = key.m <= last_fit ? std::min(group.m, last_fit) : std::max(group.m, last_fit + 1);
        }
        if (group.m != key.m) {
            if (auto* hit = selected.find(group, mode)) return hit;
        }
        std::lock_guard<std::mutex> guard(writer);
        if (auto* hit = selected.find(group, mode)) return hit;
        CUcontext current;
        check(cuCtxGetCurrent(&current), "quantizer context");
        require(current == primary->ctx, "Quantizer requires its original CUDA context");
        std::vector<std::string> files;
        size_t pilot = 0;
        for (const auto& k : kernels) {
            if (k.get() == primary) pilot = files.size();
            k->ensure(stream);
            files.push_back(k->file);
        }
        // Keep most of the L2 buffer for eviction. Dynamic scaling can read
        // the input twice (amax and packing), so give copies half the budget.
        const size_t copy_budget = tuner.options->l2_bytes / (key.dynamic ? 8 : 4);
        tune::Inputs inputs{x, key.m*input_row, 0, 0, key.m*output_row, copy_budget};
        // Static packing may read a freshly written activation. Dynamic
        // scaling already measures the reuse between amax and packing.
        inputs.measure_reuse = !key.dynamic;
        const size_t best = tuner.measure(group, key.m, files, mode, stream, inputs, pilot,
            [&](size_t i, CUstream capture, CUdeviceptr input, CUdeviceptr) {
                return launch(*kernels[i], capture, input);
            });
        selected.add(group, mode, kernels[best].get());
        return kernels[best].get();
    }
};

const char* glptx_tuning_results(const glptx_dispatch* d, const glptx_quant* q) {
    static thread_local std::string result;
    if (setup([&] {
        result = json{{"dense", d ? d->tuner->results() : json::object()},
                      {"activation_quant", q ? q->tuner.results() : json::object()}}.dump();
    })) return nullptr;
    return result.c_str();
}

int glptx_has_quantizer(const glptx_dispatch* d) {
    return d && d->quant_profile != nullptr;
}

int glptx_load_quantizer(const glptx_dispatch* d, glptx_quant** out) {
    return setup([&] {
        require(d && d->quant_profile && out, "No compatible activation quantization profile");
        *out = new glptx_quant(*d, *d->quant_profile);
    });
}

void glptx_release_quantizer(glptx_quant* q) { delete q; }

int glptx_quantize_can_fuse(const glptx_quant* q, int m, int stride, int k, int mode,
                            CUdeviceptr x, CUdeviceptr out) {
    return q && (q->generated ? fused_v2(m,stride,k,mode & ~GLPTX_DYNAMIC_SCALE,x,out)
                               : glptx_quantize_fused(m,stride,k,mode,x,out));
}

CUresult glptx_quantize(const glptx_quant* q, int m, int stride, int k, int mode,
                        CUdeviceptr x, CUdeviceptr out, CUdeviceptr scales, CUdeviceptr meta,
                        CUdeviceptr scratch, CUstream stream) {
    return glptx_quantize_for_gemm(q,m,stride,k,mode,x,out,scales,meta,scratch,0,stream);
}

int glptx_can_fuse_alpha(const glptx_dispatch* d) {
    return d && d->quant_profile && d->quant_profile->contains("abi") &&
           d->quant_profile->at("abi") == "activation_nvfp4_v2";
}

CUresult glptx_quantize_for_gemm(const glptx_quant* q, int m, int stride, int k, int mode,
                                 CUdeviceptr x, CUdeviceptr out, CUdeviceptr scales,
                                 CUdeviceptr meta, CUdeviceptr scratch, CUdeviceptr weight, CUstream stream) {
    ShapeActivationQuant s{m,stride,k};
    const bool dynamic = scratch || (mode & GLPTX_DYNAMIC_SCALE);
    mode &= ~GLPTX_DYNAMIC_SCALE;
    if (!q || mode < 0 || mode >= 16 || !x || !out || !scales || !meta ||
        ((x | out) & 1) || ((meta | scratch) & 3) || (scratch && meta == scratch) ||
        !s.valid(mode))
        return CUDA_ERROR_INVALID_VALUE;
    if (weight && (!dynamic || !q->generated || (weight & 3) || weight == meta || weight == scratch))
        return CUDA_ERROR_INVALID_VALUE;
    if (q->generated) {
        const ActivationKey key{m,stride,k,mode,dynamic,weight != 0,(x & 15) == 0};
        if ((out & 3) || (dynamic && !scratch && !fused_v2(m,stride,k,mode,x,out)))
            return CUDA_ERROR_INVALID_VALUE;
        auto launch = [&](const QuantKernel& v, CUstream st, CUdeviceptr input) {
            return run_generated(v.modes[mode], v.max_blocks, v.threads, v.decode_vectors, s,
                                 mode, dynamic, input, out, scales, meta, scratch, weight, st);
        };
        return launch_checked([&] {
            auto* kernel = q->resolve(key, stream, x, launch);
            kernel->ensure(stream);
            return launch(*kernel, stream, x);
        });
    }
    const auto* legacy = q->primary;
    const bool vector = stride == k && !(mode & 7) && !(x & 15) && !(out & 3);
    if (dynamic && glptx_quantize_fused(m, stride, k, mode, x, out)) {
        auto threads = ((unsigned(m)*k/8 + 31) / 32) * 32;
        void* args[] = {&x,&out,&scales,&meta,&m,&stride,&k,&mode};
        return cuLaunchKernel(legacy->decode,1,1,1,threads,1,1,0,stream,args,nullptr);
    }
    if (dynamic) {
        if (!scratch) return CUDA_ERROR_INVALID_VALUE;
        auto status = cuMemsetD32Async(scratch, 0, 1, stream);
        if (status != CUDA_SUCCESS) return status;
        auto blocks = std::min(legacy->max_blocks, (unsigned(m)*k/(vector ? 8 : 1) + 255)/256);
        void* args[] = {&x,&scratch,&m,&stride,&k,&mode};
        status = cuLaunchKernel(legacy->reduce,blocks,1,1,256,1,1,0,stream,args,nullptr);
        if (status != CUDA_SUCCESS) return status;
    }
    auto blocks = (((unsigned(m)+15)&~15u) * (k/(vector ? 8 : 4)) + 255)/256;
    void* args[] = {&x,&out,&scales,&meta,&scratch,&m,&stride,&k,&mode};
    return cuLaunchKernel(legacy->pack,blocks,1,1,256,1,1,0,stream,args,nullptr);
}
