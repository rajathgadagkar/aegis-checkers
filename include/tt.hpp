#pragma once

#include "types.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace checkers {

enum Bound : uint8_t {
    BOUND_NONE  = 0,
    BOUND_UPPER = 1,
    BOUND_LOWER = 2,
    BOUND_EXACT = 3
};

struct TTProbeResult {
    bool hit = false;
    uint16_t move_packed = 0;
    int score = SCORE_NONE;
    int static_eval = SCORE_NONE;
    int depth = 0;
    Bound bound = BOUND_NONE;
    bool tt_pv = false;
};

// 16-byte lockless XOR-verified TT entry; 4 entries = 64-byte cache line
struct TTEntry {
    std::atomic<uint64_t> key_xor{0};
    std::atomic<uint64_t> data_raw{0};
};

struct alignas(64) TTBucket {
    static constexpr int WAYS = 4;
    TTEntry entries[WAYS];
};

class TranspositionTable {
public:
    explicit TranspositionTable(size_t mb = 32);

    void resize(size_t mb);
    void clear();
    void new_search();

    void prefetch(uint64_t key) const;
    TTProbeResult probe(uint64_t key, int ply) const;
    void store(uint64_t key, uint16_t move_packed, int score, int static_eval,
               int depth, Bound bound, int ply, bool tt_pv);

    int hashfull() const; // permille (0..1000)

private:
    std::unique_ptr<TTBucket[]> table_;
    size_t size_ = 0;
    size_t mask_ = 0;
    uint8_t generation_ = 0;
};

} // namespace checkers
