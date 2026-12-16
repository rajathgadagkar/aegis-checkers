#include "tt.hpp"

#include <algorithm>

namespace checkers {

namespace {

inline int score_to_tt(int score, int ply) {
    if (score > SCORE_WIN_IN_MAX) return score + ply;
    if (score < -SCORE_WIN_IN_MAX) return score - ply;
    if (score > SCORE_TB_WIN_IN_MAX) return score + ply;
    if (score < -SCORE_TB_WIN_IN_MAX) return score - ply;
    return score;
}

inline int score_from_tt(int score, int ply) {
    if (score > SCORE_WIN_IN_MAX) return score - ply;
    if (score < -SCORE_WIN_IN_MAX) return score + ply;
    if (score > SCORE_TB_WIN_IN_MAX) return score - ply;
    if (score < -SCORE_TB_WIN_IN_MAX) return score + ply;
    return score;
}

inline uint64_t pack_data(uint16_t move_packed, int16_t score, int16_t eval,
                          uint8_t depth, uint8_t meta) {
    return static_cast<uint64_t>(move_packed) |
           (static_cast<uint64_t>(static_cast<uint16_t>(score)) << 16) |
           (static_cast<uint64_t>(static_cast<uint16_t>(eval)) << 32) |
           (static_cast<uint64_t>(depth) << 48) |
           (static_cast<uint64_t>(meta) << 56);
}

inline uint8_t make_meta(Bound b, uint8_t gen, bool pv) {
    return static_cast<uint8_t>((static_cast<uint8_t>(b) & 3u) |
                                ((pv ? 1u : 0u) << 2) |
                                ((gen & 31u) << 3));
}

} // namespace

TranspositionTable::TranspositionTable(size_t mb) {
    resize(mb);
}

void TranspositionTable::resize(size_t mb) {
    size_t bytes = std::max<size_t>(1, mb) * 1024ULL * 1024ULL;
    size_t num_buckets = bytes / sizeof(TTBucket);
    // Round down to power of 2
    size_t pow2 = 1;
    while ((pow2 << 1) <= num_buckets) pow2 <<= 1;
    table_.reset();
    table_ = std::make_unique<TTBucket[]>(pow2);
    size_ = pow2;
    mask_ = pow2 - 1;
    generation_ = 0;
}

void TranspositionTable::clear() {
    for (size_t i = 0; i < size_; ++i) {
        for (int w = 0; w < TTBucket::WAYS; ++w) {
            table_[i].entries[w].key_xor.store(0, std::memory_order_relaxed);
            table_[i].entries[w].data_raw.store(0, std::memory_order_relaxed);
        }
    }
    generation_ = 0;
}

void TranspositionTable::new_search() {
    generation_ = static_cast<uint8_t>((generation_ + 1) & 31u);
}

void TranspositionTable::prefetch(uint64_t key) const {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(&table_[key & mask_], 0, 1);
#else
    (void)key;
#endif
}

TTProbeResult TranspositionTable::probe(uint64_t key, int ply) const {
    TTProbeResult res;
    const TTBucket& bucket = table_[key & mask_];
    for (int i = 0; i < TTBucket::WAYS; ++i) {
        uint64_t data = bucket.entries[i].data_raw.load(std::memory_order_relaxed);
        uint64_t kx   = bucket.entries[i].key_xor.load(std::memory_order_relaxed);
        if ((kx ^ data) == key && data != 0) {
            res.hit         = true;
            res.move_packed = static_cast<uint16_t>(data & 0xFFFFu);
            int16_t raw_sc  = static_cast<int16_t>((data >> 16) & 0xFFFFu);
            int16_t raw_ev  = static_cast<int16_t>((data >> 32) & 0xFFFFu);
            res.score       = score_from_tt(raw_sc, ply);
            res.static_eval = raw_ev;
            res.depth       = static_cast<int>((data >> 48) & 0xFFu);
            uint8_t meta    = static_cast<uint8_t>((data >> 56) & 0xFFu);
            res.bound       = static_cast<Bound>(meta & 3u);
            res.tt_pv       = ((meta >> 2) & 1u) != 0;
            return res;
        }
    }
    return res;
}

void TranspositionTable::store(uint64_t key, uint16_t move_packed, int score, int static_eval,
                               int depth, Bound bound, int ply, bool tt_pv) {
    TTBucket& bucket = table_[key & mask_];
    int replace_idx = 0;
    int worst_quality = 1000000;

    for (int i = 0; i < TTBucket::WAYS; ++i) {
        uint64_t data = bucket.entries[i].data_raw.load(std::memory_order_relaxed);
        uint64_t kx   = bucket.entries[i].key_xor.load(std::memory_order_relaxed);

        if (data == 0) {
            replace_idx = i;
            break;
        }
        if ((kx ^ data) == key) {
            // Same position: preserve previous best move if new move is null
            if (move_packed == 0) {
                move_packed = static_cast<uint16_t>(data & 0xFFFFu);
            }
            int old_depth = static_cast<int>((data >> 48) & 0xFFu);
            uint8_t old_meta = static_cast<uint8_t>((data >> 56) & 0xFFu);
            uint8_t old_gen  = static_cast<uint8_t>(old_meta >> 3);
            if (old_gen == generation_ &&
                ((depth == 0 && old_depth > 0) || (bound != BOUND_EXACT && depth + 2 < old_depth))) {
                return;
            }
            replace_idx = i;
            break;
        }

        int d = static_cast<int>((data >> 48) & 0xFFu);
        uint8_t meta = static_cast<uint8_t>((data >> 56) & 0xFFu);
        uint8_t gen  = static_cast<uint8_t>(meta >> 3);
        int age = static_cast<int>((generation_ - gen) & 31u);
        int quality = d - age * 8;
        if (quality < worst_quality) {
            worst_quality = quality;
            replace_idx = i;
        }
    }

    int16_t sc = static_cast<int16_t>(std::clamp(score_to_tt(score, ply), -SCORE_INF, SCORE_INF));
    int16_t ev = static_cast<int16_t>(std::clamp(static_eval, -SCORE_INF, SCORE_INF));
    uint8_t dp = static_cast<uint8_t>(std::clamp(depth, 0, 255));
    uint8_t meta = make_meta(bound, generation_, tt_pv);

    uint64_t packed = pack_data(move_packed, sc, ev, dp, meta);
    bucket.entries[replace_idx].data_raw.store(packed, std::memory_order_relaxed);
    bucket.entries[replace_idx].key_xor.store(key ^ packed, std::memory_order_relaxed);
}

int TranspositionTable::hashfull() const {
    if (size_ == 0) return 0;
    int used = 0;
    size_t sample = std::min<size_t>(1000, size_);
    for (size_t i = 0; i < sample; ++i) {
        for (int w = 0; w < TTBucket::WAYS; ++w) {
            uint64_t data = table_[i].entries[w].data_raw.load(std::memory_order_relaxed);
            if (data != 0) {
                uint8_t meta = static_cast<uint8_t>((data >> 56) & 0xFFu);
                if ((meta >> 3) == generation_) ++used;
            }
        }
    }
    return static_cast<int>((used * 1000ULL) / (sample * TTBucket::WAYS));
}

} // namespace checkers
