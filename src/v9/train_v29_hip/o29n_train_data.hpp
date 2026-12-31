#pragma once
// ============================================================================
// Aoi-64 O29N Standalone Native C++ / RDNA4 (gfx1201) HIP Trainer
// Zero-Copy mmap Binary Data Loaders + Pinned-Memory Async H2D Batch Prefetcher
//
// Owns:
//   - V6TrainCorpus  : Zero-copy mmap loader for `.v6train` (240 B/rec + 64 B hdr)
//                      with optional balanced row cap & OX28c phase reweighting
//   - SoftQCorpus    : Zero-copy multi-shard mmap loader for 84 B SOFTQ_STRUCT
//   - ValD18Set      : `data/val_d18.bin` (24 B CORPUS_DTYPE, 0 <= move < 64)
//   - ValD20Set      : `results/v9_p2/val_d20_800.bin` (20 B V28_CLOSE_DT)
//   - Val500SoftQSet : `results/v9_p2/val500_softq.bin` (84 B SOFTQ_STRUCT)
//   - OpenAnchorSet  : Exact 18 proven exact-draw emp=58..60 opening boards
//   - O29NHostBatch / O29NDeviceBatch / O29NBatchPrefetcher (single-buffer H2D!)
//   - O29NGoldenData : Loader for `/tmp/o29n_grad_golden.bin` (magic "O29G")
//
// Compiles cleanly under BOTH pure host `g++ -std=c++20` (CPU unit tests)
// AND `hipcc -std=c++20 --offload-arch=gfx1201` (zero CUDA!).
// ============================================================================

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <numeric>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#define O29N_HAS_HIP 1
#else
#define O29N_HAS_HIP 0
#endif

#include "o29n_train_common.hpp"

namespace o29n_train {

// ============================================================================
// Exact Packed On-Disk Binary Record Layouts
// ============================================================================
static constexpr uint32_t MAGIC_V6TRAIN = 0x5436564Fu; // "OV6T"

#pragma pack(push, 1)
struct V6TrainHeader {
    uint32_t magic;
    uint32_t version;
    uint64_t n_recs;
    uint8_t  reserved[48];
};
static_assert(sizeof(V6TrainHeader) == 64, "V6TrainHeader must be 64 B");

struct V6TrainDiskRec {
    uint64_t P;
    uint64_t O;
    int8_t   move;
    int8_t   value;
    uint8_t  empties;
    uint8_t  flags;
    float    w_val;
    float    w_pol;
    float    t_val_w;
    float    t_val;
    float    t_win;
    uint16_t t_pol[64];  // IEEE-754 FP16 raw bits
    int8_t   q_soft[64]; // <= -100 means invalid
    uint8_t  pad[8];
};
static_assert(sizeof(V6TrainDiskRec) == 240, "V6TrainDiskRec must be 240 B");

struct SoftQDiskRec {
    uint64_t P;
    uint64_t O;
    int8_t   move;
    int8_t   value;
    uint8_t  empties;
    uint8_t  flags;
    int8_t   q[64];      // <= -100 means invalid
};
static_assert(sizeof(SoftQDiskRec) == 84, "SoftQDiskRec must be 84 B");

struct ValD18DiskRec {
    uint64_t P;
    uint64_t O;
    int8_t   best_move;
    int8_t   value;
    uint8_t  empties;
    int8_t   game_result;
    uint8_t  num_legal;
    uint8_t  flags;
    uint16_t game_id;
};
static_assert(sizeof(ValD18DiskRec) == 24, "ValD18DiskRec must be 24 B");

struct ValD20DiskRec {
    uint64_t P;
    uint64_t O;
    uint8_t  move;
    int8_t   val;
    uint8_t  empties;
    uint8_t  flags;
};
static_assert(sizeof(ValD20DiskRec) == 20, "ValD20DiskRec must be 20 B");
#pragma pack(pop)

// ============================================================================
// Fast Deterministic PRNG (SplitMix64 + Xoshiro256** style 64-bit generator)
// ============================================================================
struct FastRng64 {
    uint64_t s;
    explicit FastRng64(uint64_t seed = 777ULL) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    inline uint64_t next_u64() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    inline uint32_t next_u32() { return (uint32_t)(next_u64() >> 32); }
    inline uint64_t uniform_u64(uint64_t n) {
        return n ? (next_u64() % n) : 0ULL;
    }
    inline uint8_t next_sym8() { return (uint8_t)(next_u64() & 7ULL); }
};

// ============================================================================
// RAII Zero-Copy Read-Only mmap Wrapper
// ============================================================================
class MmapFile {
public:
    MmapFile() = default;
    ~MmapFile() { close_map(); }

    MmapFile(const MmapFile&) = delete;
    MmapFile& operator=(const MmapFile&) = delete;

    MmapFile(MmapFile&& other) noexcept
        : fd_(other.fd_), data_(other.data_), size_(other.size_) {
        other.fd_ = -1;
        other.data_ = nullptr;
        other.size_ = 0;
    }
    MmapFile& operator=(MmapFile&& other) noexcept {
        if (this != &other) {
            close_map();
            fd_ = other.fd_;
            data_ = other.data_;
            size_ = other.size_;
            other.fd_ = -1;
            other.data_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    bool open_ro(const std::string& path, bool random_access = true) {
        close_map();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) return false;
        struct stat st {};
        if (::fstat(fd_, &st) != 0 || st.st_size <= 0) {
            ::close(fd_);
            fd_ = -1;
            return false;
        }
        size_ = (size_t)st.st_size;
        void* p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (p == MAP_FAILED) {
            ::close(fd_);
            fd_ = -1;
            size_ = 0;
            return false;
        }
        ::madvise(p, size_, random_access ? MADV_RANDOM : MADV_SEQUENTIAL);
        data_ = reinterpret_cast<const uint8_t*>(p);
        return true;
    }

    void close_map() {
        if (data_ && size_ > 0) {
            ::munmap(const_cast<uint8_t*>(data_), size_);
        }
        if (fd_ >= 0) {
            ::close(fd_);
        }
        fd_ = -1;
        data_ = nullptr;
        size_ = 0;
    }

    const uint8_t* data() const { return data_; }
    size_t         size() const { return size_; }
    bool           valid() const { return data_ != nullptr && size_ > 0; }

private:
    int            fd_   = -1;
    const uint8_t* data_ = nullptr;
    size_t         size_ = 0;
};

// ============================================================================
// 1. Zero-Copy `.v6train` Main Training Corpus Loader
// ============================================================================
class V6TrainCorpus {
public:
    float end_downw = 0.80f;
    float mid_upw   = 1.35f;

    bool open(const std::string& path, size_t max_rows = 0, float end_dw = 0.80f, float mid_uw = 1.35f) {
        end_downw = end_dw;
        mid_upw   = mid_uw;
        if (!map_.open_ro(path, /*random_access=*/true)) {
            std::fprintf(stderr, "[V6TrainCorpus] ERROR: failed to mmap %s\n", path.c_str());
            return false;
        }
        if (map_.size() < sizeof(V6TrainHeader)) {
            std::fprintf(stderr, "[V6TrainCorpus] ERROR: file too small (%zu B)\n", map_.size());
            map_.close_map();
            return false;
        }
        V6TrainHeader hdr {};
        std::memcpy(&hdr, map_.data(), sizeof(hdr));
        if (hdr.magic != MAGIC_V6TRAIN) {
            std::fprintf(stderr, "[V6TrainCorpus] ERROR: bad magic 0x%08X in %s\n", hdr.magic, path.c_str());
            map_.close_map();
            return false;
        }
        size_t avail = (map_.size() - sizeof(V6TrainHeader)) / sizeof(V6TrainDiskRec);
        size_t total = std::min<size_t>((size_t)hdr.n_recs, avail);
        n_total_ = total;
        n_used_  = (max_rows > 0 && max_rows < total) ? max_rows : total;
        recs_    = reinterpret_cast<const V6TrainDiskRec*>(map_.data() + sizeof(V6TrainHeader));
        return n_used_ > 0;
    }

    inline size_t size() const { return n_used_; }
    inline size_t total_on_disk() const { return n_total_; }
    inline const V6TrainDiskRec& rec(size_t i) const { return recs_[i]; }

    // Exact OX28c phase reweighting (matching train_v29_int4_export.py lines 654-665 1:1!)
    inline void phase_weights(const V6TrainDiskRec& r, float& out_w_val, float& out_w_pol, float& out_w_eg) const {
        out_w_eg = r.w_val;
        float wv = r.w_val;
        float wp = r.w_pol;
        int em = (int)r.empties;
        if (em <= 14) {
            wv *= end_downw;
            wp *= end_downw;
        } else if (em <= 18) {
            float m = 0.5f * (1.0f + end_downw);
            wv *= m;
            wp *= m;
        } else if (em >= 22) {
            wv *= mid_upw;
            wp *= (0.60f + 0.40f * mid_upw);
        }
        out_w_val = wv;
        out_w_pol = wp;
    }

private:
    MmapFile              map_;
    const V6TrainDiskRec* recs_    = nullptr;
    size_t                n_total_ = 0;
    size_t                n_used_  = 0;
};

// ============================================================================
// 2. Zero-Copy Multi-Shard 84 B Soft-Q Corpus Loader
// ============================================================================
class SoftQCorpus {
public:
    bool open_csv(const std::string& csv_paths) {
        shards_.clear();
        prefix_.clear();
        total_ = 0;
        std::stringstream ss(csv_paths);
        std::string item;
        while (std::getline(ss, item, ',')) {
            // Trim whitespace
            size_t a = item.find_first_not_of(" \t\r\n");
            if (a == std::string::npos) continue;
            size_t b = item.find_last_not_of(" \t\r\n");
            std::string path = item.substr(a, b - a + 1);
            if (path.empty()) continue;

            MmapFile mf;
            if (!mf.open_ro(path, /*random_access=*/true)) {
                continue; // Match Python behavior: silently skip missing optional shards
            }
            if (mf.size() < sizeof(SoftQDiskRec) || (mf.size() % sizeof(SoftQDiskRec)) != 0) {
                std::fprintf(stderr, "[SoftQCorpus] WARN: skipping malformed shard %s (%zu B)\n",
                             path.c_str(), mf.size());
                continue;
            }
            size_t n = mf.size() / sizeof(SoftQDiskRec);
            Shard sh;
            sh.recs = reinterpret_cast<const SoftQDiskRec*>(mf.data());
            sh.n    = n;
            sh.map  = std::move(mf);
            shards_.push_back(std::move(sh));
            total_ += n;
            prefix_.push_back(total_);
        }
        return total_ > 0;
    }

    inline size_t size() const { return total_; }
    inline size_t num_shards() const { return shards_.size(); }

    inline const SoftQDiskRec& rec(size_t global_idx) const {
        // Binary search over ~1..20 shards (O(log S), ~3 ns)
        auto it = std::upper_bound(prefix_.begin(), prefix_.end(), global_idx);
        size_t s = (size_t)(it - prefix_.begin());
        size_t base = (s == 0) ? 0 : prefix_[s - 1];
        return shards_[s].recs[global_idx - base];
    }

private:
    struct Shard {
        MmapFile            map;
        const SoftQDiskRec* recs = nullptr;
        size_t              n    = 0;
    };
    std::vector<Shard>  shards_;
    std::vector<size_t> prefix_;
    size_t              total_ = 0;
};

// ============================================================================
// 3. Validation Datasets & Exact-Draw Opening Anchor (emp=58..60, N=18)
// ============================================================================
struct ValBoardSet {
    std::vector<uint64_t> P;
    std::vector<uint64_t> O;
    std::vector<int32_t>  move;
    std::vector<float>    value;
    std::vector<float>    empties;
    std::vector<float>    q_all; // Only populated for Val500SoftQSet ([N * 64])

    inline size_t size() const { return P.size(); }
    inline bool   empty() const { return P.empty(); }
};

inline bool load_val_d18(const std::string& path, ValBoardSet& out) {
    MmapFile mf;
    if (!mf.open_ro(path, /*random_access=*/false)) return false;
    size_t n_raw = mf.size() / sizeof(ValD18DiskRec);
    const auto* recs = reinterpret_cast<const ValD18DiskRec*>(mf.data());
    out.P.clear(); out.O.clear(); out.move.clear(); out.value.clear(); out.empties.clear(); out.q_all.clear();
    out.P.reserve(n_raw); out.O.reserve(n_raw); out.move.reserve(n_raw);
    out.value.reserve(n_raw); out.empties.reserve(n_raw);
    for (size_t i = 0; i < n_raw; ++i) {
        int mv = (int)recs[i].best_move;
        if (mv < 0 || mv >= 64) continue;
        out.P.push_back(recs[i].P);
        out.O.push_back(recs[i].O);
        out.move.push_back(mv);
        out.value.push_back((float)recs[i].value);
        out.empties.push_back((float)recs[i].empties);
    }
    return !out.empty();
}

inline bool load_val_d20_800(const std::string& path, ValBoardSet& out) {
    MmapFile mf;
    if (!mf.open_ro(path, /*random_access=*/false)) return false;
    size_t n = mf.size() / sizeof(ValD20DiskRec);
    const auto* recs = reinterpret_cast<const ValD20DiskRec*>(mf.data());
    out.P.resize(n); out.O.resize(n); out.move.resize(n); out.value.resize(n); out.empties.resize(n);
    out.q_all.clear();
    for (size_t i = 0; i < n; ++i) {
        out.P[i]       = recs[i].P;
        out.O[i]       = recs[i].O;
        out.move[i]    = (int32_t)recs[i].move;
        out.value[i]   = (float)recs[i].val;
        out.empties[i] = (float)recs[i].empties;
    }
    return !out.empty();
}

inline bool load_val500_softq(const std::string& path, ValBoardSet& out) {
    MmapFile mf;
    if (!mf.open_ro(path, /*random_access=*/false)) return false;
    if (mf.size() < sizeof(SoftQDiskRec) || (mf.size() % sizeof(SoftQDiskRec)) != 0) return false;
    size_t n = mf.size() / sizeof(SoftQDiskRec);
    const auto* recs = reinterpret_cast<const SoftQDiskRec*>(mf.data());
    out.P.resize(n); out.O.resize(n); out.move.resize(n); out.value.resize(n); out.empties.resize(n);
    out.q_all.resize(n * 64);
    for (size_t i = 0; i < n; ++i) {
        out.P[i]       = recs[i].P;
        out.O[i]       = recs[i].O;
        out.move[i]    = (int32_t)recs[i].move;
        out.value[i]   = (float)recs[i].value;
        out.empties[i] = (float)recs[i].empties;
        for (int sq = 0; sq < 64; ++sq) {
            out.q_all[i * 64 + sq] = (float)recs[i].q[sq];
        }
    }
    return !out.empty();
}

// Exact bitboard move application matching `_apply_othello_move_py` 1:1
inline bool apply_othello_move_bb(uint64_t P, uint64_t O, int sq, uint64_t& next_P, uint64_t& next_O) {
    uint64_t occ = P | O;
    if ((occ >> sq) & 1ULL) return false;
    int r0 = sq >> 3, c0 = sq & 7;
    uint64_t flips = 0ULL;
    for (int dr = -1; dr <= 1; ++dr) {
        for (int dc = -1; dc <= 1; ++dc) {
            if (dr == 0 && dc == 0) continue;
            int r = r0 + dr, c = c0 + dc;
            uint64_t line = 0ULL;
            while (r >= 0 && r < 8 && c >= 0 && c < 8) {
                uint64_t bit = 1ULL << (r * 8 + c);
                if (O & bit) {
                    line |= bit;
                } else if (P & bit) {
                    flips |= line;
                    break;
                } else {
                    break;
                }
                r += dr;
                c += dc;
            }
        }
    }
    if (!flips) return false;
    next_P = O ^ flips;
    next_O = P | (1ULL << sq) | flips;
    return true;
}

// Exact 18 proven exact-draw emp=58..60 opening boards matching `build_exact_draw_open_anchor()` 1:1!
inline ValBoardSet build_open_anchor_18() {
    static constexpr uint64_t INIT_BLACK_BB = (1ULL << 28) | (1ULL << 35);
    static constexpr uint64_t INIT_WHITE_BB = (1ULL << 27) | (1ULL << 36);

    ValBoardSet out;
    auto has_pos = [&](uint64_t p, uint64_t o) -> bool {
        for (size_t i = 0; i < out.P.size(); ++i) {
            if (out.P[i] == p && out.O[i] == o) return true;
        }
        return false;
    };
    auto add_pos = [&](uint64_t p, uint64_t o, float emp) {
        if (!has_pos(p, o)) {
            out.P.push_back(p);
            out.O.push_back(o);
            out.move.push_back(0);
            out.value.push_back(0.0f);
            out.empties.push_back(emp);
        }
    };

    add_pos(INIT_BLACK_BB, INIT_WHITE_BB, 60.0f);
    add_pos(INIT_WHITE_BB, INIT_BLACK_BB, 60.0f);

    std::vector<std::pair<uint64_t, uint64_t>> ply1;
    for (int sq = 0; sq < 64; ++sq) {
        uint64_t np = 0, no = 0;
        if (apply_othello_move_bb(INIT_BLACK_BB, INIT_WHITE_BB, sq, np, no)) {
            add_pos(np, no, 59.0f);
            ply1.emplace_back(np, no);
        }
    }
    for (const auto& st : ply1) {
        for (int sq = 0; sq < 64; ++sq) {
            uint64_t np = 0, no = 0;
            if (apply_othello_move_bb(st.first, st.second, sq, np, no)) {
                add_pos(np, no, 58.0f);
            }
        }
    }
    return out;
}

// ============================================================================
// 4. Single-Contiguous-Allocation Batch Layout (Pinned Host + GPU Device)
//    Enables ONE single `hipMemcpyAsync` per training step!
// ============================================================================
struct BatchOffsets {
    size_t off_P       = 0;
    size_t off_O       = 0;
    size_t off_sym     = 0;
    size_t off_flags   = 0;
    size_t off_move    = 0;
    size_t off_y_val   = 0;
    size_t off_w_val   = 0;
    size_t off_w_pol   = 0;
    size_t off_w_eg    = 0;
    size_t off_t_val   = 0;
    size_t off_t_val_w = 0;
    size_t off_t_win   = 0;
    size_t off_t_pol   = 0;
    size_t off_q_soft  = 0;
    size_t total_bytes = 0;

    static inline size_t align64(size_t x) { return (x + 63ULL) & ~63ULL; }

    static BatchOffsets compute(int max_B_tot) {
        BatchOffsets o;
        size_t B = (size_t)std::max(1, max_B_tot);
        size_t cur = 0;
        auto alloc = [&](size_t bytes) {
            size_t off = cur;
            cur = align64(cur + bytes);
            return off;
        };
        o.off_P       = alloc(B * sizeof(uint64_t));
        o.off_O       = alloc(B * sizeof(uint64_t));
        o.off_sym     = alloc(B * sizeof(uint8_t));
        o.off_flags   = alloc(B * sizeof(uint8_t));
        o.off_move    = alloc(B * sizeof(int32_t));
        o.off_y_val   = alloc(B * sizeof(float));
        o.off_w_val   = alloc(B * sizeof(float));
        o.off_w_pol   = alloc(B * sizeof(float));
        o.off_w_eg    = alloc(B * sizeof(float));
        o.off_t_val   = alloc(B * sizeof(float));
        o.off_t_val_w = alloc(B * sizeof(float));
        o.off_t_win   = alloc(B * sizeof(float));
        o.off_t_pol   = alloc(B * 64ULL * sizeof(float));
        o.off_q_soft  = alloc(B * 64ULL * sizeof(float));
        o.total_bytes = cur;
        return o;
    }

    O29NBatchView bind(uint8_t* base, int B_main, int B_sq, int B_anc) const {
        O29NBatchView v;
        v.B_main  = B_main;
        v.B_sq    = B_sq;
        v.B_anc   = B_anc;
        v.P       = reinterpret_cast<uint64_t*>(base + off_P);
        v.O       = reinterpret_cast<uint64_t*>(base + off_O);
        v.sym     = reinterpret_cast<uint8_t*> (base + off_sym);
        v.flags   = reinterpret_cast<uint8_t*> (base + off_flags);
        v.move    = reinterpret_cast<int32_t*> (base + off_move);
        v.y_val   = reinterpret_cast<float*>   (base + off_y_val);
        v.w_val   = reinterpret_cast<float*>   (base + off_w_val);
        v.w_pol   = reinterpret_cast<float*>   (base + off_w_pol);
        v.w_eg    = reinterpret_cast<float*>   (base + off_w_eg);
        v.t_val   = reinterpret_cast<float*>   (base + off_t_val);
        v.t_val_w = reinterpret_cast<float*>   (base + off_t_val_w);
        v.t_win   = reinterpret_cast<float*>   (base + off_t_win);
        v.t_pol   = reinterpret_cast<float*>   (base + off_t_pol);
        v.q_soft  = reinterpret_cast<float*>   (base + off_q_soft);
        return v;
    }
};

class O29NHostBatch {
public:
    O29NHostBatch() = default;
    ~O29NHostBatch() { release(); }

    O29NHostBatch(const O29NHostBatch&) = delete;
    O29NHostBatch& operator=(const O29NHostBatch&) = delete;

    bool allocate(int max_B_tot) {
        release();
        max_B_ = max_B_tot;
        offs_  = BatchOffsets::compute(max_B_tot);
#if O29N_HAS_HIP
        hipError_t err = hipHostMalloc(reinterpret_cast<void**>(&buf_), offs_.total_bytes, hipHostMallocDefault);
        if (err == hipSuccess && buf_) {
            pinned_ = true;
            return true;
        }
#endif
        buf_ = reinterpret_cast<uint8_t*>(std::aligned_alloc(64, offs_.total_bytes));
        pinned_ = false;
        return buf_ != nullptr;
    }

    void release() {
        if (buf_) {
#if O29N_HAS_HIP
            if (pinned_) {
                (void)hipHostFree(buf_);
            } else {
                std::free(buf_);
            }
#else
            std::free(buf_);
#endif
            buf_ = nullptr;
        }
        pinned_ = false;
        max_B_  = 0;
        view_   = O29NBatchView{};
    }

    // Pack one training batch directly from zero-copy mmap corpora into pinned host buffer!
    void fill(
        const V6TrainCorpus& main_corpus,
        const uint32_t*      main_indices,
        int                  B_main,
        const SoftQCorpus*   sq_corpus,
        int                  B_sq,
        const ValBoardSet*   open_anc,
        bool                 include_anc,
        FastRng64&           rng,
        const SoftQCorpus*   sq800_corpus = nullptr,
        int                  B_sq_800     = 0
    ) {
        int B_anc = (include_anc && open_anc && !open_anc->empty()) ? (int)open_anc->size() : 0;
        int actual_B_sq_800  = (sq800_corpus && sq800_corpus->size() > 0 && B_sq_800 > 0)
                             ? std::min(B_sq_800, std::max(0, B_sq)) : 0;
        int actual_B_sq_base = (sq_corpus && sq_corpus->size() > 0)
                             ? std::max(0, B_sq - actual_B_sq_800) : 0;
        int actual_B_sq      = actual_B_sq_base + actual_B_sq_800;
        assert(B_main + actual_B_sq + B_anc <= max_B_);
        view_ = offs_.bind(buf_, B_main, actual_B_sq, B_anc);

        // 1) Main .v6train records [0 .. B_main-1]
        for (int i = 0; i < B_main; ++i) {
            const V6TrainDiskRec& r = main_corpus.rec((size_t)main_indices[i]);
            view_.P[i]     = r.P;
            view_.O[i]     = r.O;
            view_.sym[i]   = rng.next_sym8();
            view_.flags[i] = r.flags & (BF_IS_D10_SQ | BF_IS_D9_SQ | BF_IS_DEEP | BF_EG_OK);
            view_.move[i]  = (int32_t)r.move;
            view_.y_val[i] = (float)r.value;
            main_corpus.phase_weights(r, view_.w_val[i], view_.w_pol[i], view_.w_eg[i]);
            view_.t_val[i]   = r.t_val;
            view_.t_val_w[i] = r.t_val_w;
            view_.t_win[i]   = r.t_win;
            float* tp = view_.t_pol + (size_t)i * 64ULL;
            float* qs = view_.q_soft + (size_t)i * 64ULL;
            for (int sq = 0; sq < 64; ++sq) {
                tp[sq] = othello_v9::v28_fp16_to_f32_host(r.t_pol[sq]);
                qs[sq] = (float)r.q_soft[sq];
            }
        }

        // 2) Soft-Q records [B_main .. B_main + actual_B_sq - 1] (base V38 + optional upweighted 8.0.0 L20)
        auto pack_sq_rec = [&](int dst, const SoftQDiskRec& r) {
            view_.P[dst]       = r.P;
            view_.O[dst]       = r.O;
            view_.sym[dst]     = rng.next_sym8();
            view_.flags[dst]   = BF_IS_SOFTQ;
            view_.move[dst]    = (int32_t)r.move;
            view_.y_val[dst]   = (float)r.value;
            view_.w_val[dst]   = 1.0f;
            view_.w_pol[dst]   = 1.0f;
            view_.w_eg[dst]    = 1.0f;
            view_.t_val[dst]   = 0.0f;
            view_.t_val_w[dst] = 0.0f;
            view_.t_win[dst]   = 0.0f;
            float* tp = view_.t_pol + (size_t)dst * 64ULL;
            float* qs = view_.q_soft + (size_t)dst * 64ULL;
            std::memset(tp, 0, 64 * sizeof(float));
            for (int sq = 0; sq < 64; ++sq) {
                qs[sq] = (float)r.q[sq];
            }
        };
        const size_t n_sq = sq_corpus ? sq_corpus->size() : 0;
        for (int j = 0; j < actual_B_sq_base; ++j) {
            pack_sq_rec(B_main + j, sq_corpus->rec((size_t)rng.uniform_u64(n_sq)));
        }
        const size_t n_sq800 = sq800_corpus ? sq800_corpus->size() : 0;
        for (int j = 0; j < actual_B_sq_800; ++j) {
            pack_sq_rec(B_main + actual_B_sq_base + j, sq800_corpus->rec((size_t)rng.uniform_u64(n_sq800)));
        }

        // 3) Opening exact-draw anchor [B_main + actual_B_sq .. B_tot - 1]
        for (int k = 0; k < B_anc; ++k) {
            int dst = B_main + actual_B_sq + k;
            view_.P[dst]       = open_anc->P[(size_t)k];
            view_.O[dst]       = open_anc->O[(size_t)k];
            view_.sym[dst]     = rng.next_sym8();
            view_.flags[dst]   = BF_IS_ANCHOR;
            view_.move[dst]    = 0;
            view_.y_val[dst]   = 0.0f;
            view_.w_val[dst]   = 1.0f;
            view_.w_pol[dst]   = 0.0f;
            view_.w_eg[dst]    = 0.0f;
            view_.t_val[dst]   = 0.0f;
            view_.t_val_w[dst] = 0.0f;
            view_.t_win[dst]   = 0.0f;
            float* tp = view_.t_pol + (size_t)dst * 64ULL;
            float* qs = view_.q_soft + (size_t)dst * 64ULL;
            std::memset(tp, 0, 64 * sizeof(float));
            for (int sq = 0; sq < 64; ++sq) qs[sq] = -127.0f;
        }
    }

    inline const O29NBatchView& view() const { return view_; }
    inline O29NBatchView&       view_mut() { return view_; }
    inline uint8_t*             raw_bytes() { return buf_; }
    inline const uint8_t*       raw_bytes() const { return buf_; }
    inline size_t               total_bytes() const { return offs_.total_bytes; }
    inline const BatchOffsets&  offsets() const { return offs_; }
    inline bool                 is_pinned() const { return pinned_; }
    inline int                  capacity() const { return max_B_; }

private:
    uint8_t*      buf_    = nullptr;
    bool          pinned_ = false;
    int           max_B_  = 0;
    BatchOffsets  offs_{};
    O29NBatchView view_{};
};

#if O29N_HAS_HIP
class O29NDeviceBatch {
public:
    O29NDeviceBatch() = default;
    ~O29NDeviceBatch() { release(); }

    O29NDeviceBatch(const O29NDeviceBatch&) = delete;
    O29NDeviceBatch& operator=(const O29NDeviceBatch&) = delete;

    bool allocate(int max_B_tot) {
        release();
        max_B_ = max_B_tot;
        offs_  = BatchOffsets::compute(max_B_tot);
        hipError_t err = hipMalloc(reinterpret_cast<void**>(&dev_buf_), offs_.total_bytes);
        if (err != hipSuccess || !dev_buf_) {
            dev_buf_ = nullptr;
            return false;
        }
        return true;
    }

    void release() {
        if (dev_buf_) {
            (void)hipFree(dev_buf_);
            dev_buf_ = nullptr;
        }
        max_B_ = 0;
        view_  = O29NBatchView{};
    }

    // Single contiguous async H2D transfer for all 14 batch arrays!
    hipError_t copy_from_host_async(const O29NHostBatch& host, hipStream_t stream) {
        const auto& hv = host.view();
        assert(hv.B_tot() <= max_B_);
        view_ = offs_.bind(dev_buf_, hv.B_main, hv.B_sq, hv.B_anc);
        return hipMemcpyAsync(dev_buf_, host.raw_bytes(), host.total_bytes(), hipMemcpyHostToDevice, stream);
    }

    inline const O29NBatchView& view() const { return view_; }
    inline int                  capacity() const { return max_B_; }

private:
    uint8_t*      dev_buf_ = nullptr;
    int           max_B_   = 0;
    BatchOffsets  offs_{};
    O29NBatchView view_{};
};

// Double-buffered Epoch Prefetcher: packs batch k+1 on host while GPU computes batch k!
class O29NBatchPrefetcher {
public:
    bool init(int max_B_tot, uint64_t seed = 777ULL) {
        rng_ = FastRng64(seed);
        for (int s = 0; s < 2; ++s) {
            if (!host_[s].allocate(max_B_tot)) return false;
            if (!dev_[s].allocate(max_B_tot)) return false;
            if (hipEventCreateWithFlags(&ready_[s], hipEventDisableTiming) != hipSuccess) return false;
            if (hipEventCreateWithFlags(&done_[s],  hipEventDisableTiming) != hipSuccess) return false;
            slot_copy_in_flight_[s] = false;
            slot_has_done_[s]       = false;
        }
        if (hipStreamCreateWithFlags(&copy_stream_, hipStreamNonBlocking) != hipSuccess) return false;
        inited_ = true;
        return true;
    }

    ~O29NBatchPrefetcher() { destroy(); }

    void destroy() {
        if (!inited_) return;
        for (int s = 0; s < 2; ++s) {
            if (ready_[s]) { (void)hipEventDestroy(ready_[s]); ready_[s] = nullptr; }
            if (done_[s])  { (void)hipEventDestroy(done_[s]);  done_[s]  = nullptr; }
            slot_copy_in_flight_[s] = false;
            slot_has_done_[s]       = false;
            dev_[s].release();
            host_[s].release();
        }
        if (copy_stream_) { (void)hipStreamDestroy(copy_stream_); copy_stream_ = nullptr; }
        inited_ = false;
    }

    void begin_epoch(size_t N_main, int B_main) {
        perm_.resize(N_main);
        std::iota(perm_.begin(), perm_.end(), 0u);
        // Fisher-Yates shuffle
        for (size_t i = N_main; i > 1; --i) {
            size_t j = (size_t)rng_.uniform_u64(i);
            std::swap(perm_[i - 1], perm_[j]);
        }
        B_main_ = B_main;
        steps_per_epoch_ = (int)(N_main / (size_t)std::max(1, B_main));
    }

    inline int steps_per_epoch() const { return steps_per_epoch_; }

    // Wait until previous compute (done_[slot]) AND H2D copy (ready_[slot]) on `slot` finish,
    // then safely pack host_[slot] and launch async H2D copy into dev_[slot] on copy_stream_.
    void enqueue_step(
        int                  slot,
        int                  step,
        const V6TrainCorpus& main_corpus,
        const SoftQCorpus*   sq_corpus,
        int                  B_sq,
        const ValBoardSet*   open_anc,
        bool                 include_anc,
        const SoftQCorpus*   sq800_corpus = nullptr,
        int                  B_sq_800     = 0
    ) {
        assert(slot == 0 || slot == 1);
        assert(step >= 0 && step < steps_per_epoch_);
        if (slot_has_done_[slot]) {
            (void)hipEventSynchronize(done_[slot]);
            slot_has_done_[slot]       = false;
            slot_copy_in_flight_[slot] = false;
        } else if (slot_copy_in_flight_[slot]) {
            (void)hipEventSynchronize(ready_[slot]);
            slot_copy_in_flight_[slot] = false;
        }
        const uint32_t* idx = perm_.data() + (size_t)step * (size_t)B_main_;
        host_[slot].fill(main_corpus, idx, B_main_, sq_corpus, B_sq, open_anc, include_anc, rng_, sq800_corpus, B_sq_800);
        (void)dev_[slot].copy_from_host_async(host_[slot], copy_stream_);
        (void)hipEventRecord(ready_[slot], copy_stream_);
        slot_copy_in_flight_[slot] = true;
    }

    // Make compute_stream wait for slot's H2D copy, then return device batch view
    const O29NBatchView& await_slot(int slot, hipStream_t compute_stream) {
        (void)hipStreamWaitEvent(compute_stream, ready_[slot], 0);
        return dev_[slot].view();
    }

    // Record completion event on compute_stream right after forward_backward finishes reading dev_[slot]
    void mark_done(int slot, hipStream_t compute_stream) {
        assert(slot == 0 || slot == 1);
        (void)hipEventRecord(done_[slot], compute_stream);
        slot_has_done_[slot] = true;
    }

    inline hipStream_t copy_stream() const { return copy_stream_; }

private:
    bool                  inited_ = false;
    FastRng64             rng_{777ULL};
    std::vector<uint32_t> perm_;
    int                   B_main_ = 0;
    int                   steps_per_epoch_ = 0;
    O29NHostBatch         host_[2];
    O29NDeviceBatch       dev_[2];
    hipEvent_t            ready_[2] = {nullptr, nullptr};
    hipEvent_t            done_[2]  = {nullptr, nullptr};
    bool                  slot_copy_in_flight_[2] = {false, false};
    bool                  slot_has_done_[2]       = {false, false};
    hipStream_t           copy_stream_ = nullptr;
};
#endif // O29N_HAS_HIP

// ============================================================================
// 5. Golden Parity File Loader (`/tmp/o29n_grad_golden.bin`, magic "O29G")
//    Lets C++/HIP unit tests verify forward outputs + all 117 param gradients!
// ============================================================================
struct O29NGoldenData {
    O29NGoldenHeader   hdr{};
    O29NHostBatch      batch;
    std::vector<float> params_fp32;
    std::vector<float> out_val;
    std::vector<float> out_win;
    std::vector<float> out_pol;
    std::vector<float> out_aux_eg;
    std::vector<float> out_q_sq;
    std::vector<float> out_w_sq;
    std::vector<float> grads_fp32;

    bool load(const std::string& path) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) {
            std::fprintf(stderr, "[O29NGoldenData] ERROR: cannot open %s\n", path.c_str());
            return false;
        }
        auto rd = [&](void* dst, size_t nbytes) -> bool {
            return nbytes == 0 || std::fread(dst, 1, nbytes, f) == nbytes;
        };
        if (!rd(&hdr, sizeof(hdr))) { std::fclose(f); return false; }
        if (hdr.magic != MAGIC_O29N_GOLDEN || hdr.version != 1 ||
            hdr.n_tensors != N_TENSORS || hdr.total_floats != TOTAL_PARAM_FLOATS) {
            std::fprintf(stderr, "[O29NGoldenData] ERROR: bad header in %s (magic=0x%08X n=%d tot=%d)\n",
                         path.c_str(), hdr.magic, hdr.n_tensors, hdr.total_floats);
            std::fclose(f);
            return false;
        }
        int B_tot = hdr.B_main + hdr.B_sq + hdr.B_anc;
        if (B_tot <= 0 || !batch.allocate(B_tot)) { std::fclose(f); return false; }
        batch.view_mut() = batch.offsets().bind(batch.raw_bytes(), hdr.B_main, hdr.B_sq, hdr.B_anc);
        auto& v = batch.view_mut();

        bool ok = true;
        ok = ok && rd(v.P,       (size_t)B_tot * sizeof(uint64_t));
        ok = ok && rd(v.O,       (size_t)B_tot * sizeof(uint64_t));
        ok = ok && rd(v.sym,     (size_t)B_tot * sizeof(uint8_t));
        ok = ok && rd(v.flags,   (size_t)B_tot * sizeof(uint8_t));
        ok = ok && rd(v.move,    (size_t)B_tot * sizeof(int32_t));
        ok = ok && rd(v.y_val,   (size_t)B_tot * sizeof(float));
        ok = ok && rd(v.w_val,   (size_t)B_tot * sizeof(float));
        ok = ok && rd(v.w_pol,   (size_t)B_tot * sizeof(float));
        ok = ok && rd(v.w_eg,    (size_t)B_tot * sizeof(float));
        ok = ok && rd(v.t_val,   (size_t)B_tot * sizeof(float));
        ok = ok && rd(v.t_val_w, (size_t)B_tot * sizeof(float));
        ok = ok && rd(v.t_win,   (size_t)B_tot * sizeof(float));
        ok = ok && rd(v.t_pol,   (size_t)B_tot * 64ULL * sizeof(float));
        ok = ok && rd(v.q_soft,  (size_t)B_tot * 64ULL * sizeof(float));

        params_fp32.resize((size_t)TOTAL_PARAM_FLOATS);
        out_val.resize((size_t)B_tot);
        out_win.resize((size_t)B_tot);
        out_pol.resize((size_t)B_tot * 64ULL);
        out_aux_eg.resize((size_t)B_tot);
        out_q_sq.resize((size_t)B_tot * 64ULL);
        out_w_sq.resize((size_t)B_tot * 64ULL);
        grads_fp32.resize((size_t)TOTAL_PARAM_FLOATS);

        ok = ok && rd(params_fp32.data(), params_fp32.size() * sizeof(float));
        ok = ok && rd(out_val.data(),     out_val.size()     * sizeof(float));
        ok = ok && rd(out_win.data(),     out_win.size()     * sizeof(float));
        ok = ok && rd(out_pol.data(),     out_pol.size()     * sizeof(float));
        ok = ok && rd(out_aux_eg.data(),  out_aux_eg.size()  * sizeof(float));
        ok = ok && rd(out_q_sq.data(),    out_q_sq.size()    * sizeof(float));
        ok = ok && rd(out_w_sq.data(),    out_w_sq.size()    * sizeof(float));
        ok = ok && rd(grads_fp32.data(),  grads_fp32.size()  * sizeof(float));
        std::fclose(f);
        return ok;
    }
};

} // namespace o29n_train
