#pragma once

#include <cstdint>

namespace checkers::training_rng {

// SplitMix64 finalizer: deterministic, stateless and independent of worker scheduling.
inline uint64_t mix64(uint64_t value) noexcept {
    value += 0x9E3779B97F4A7C15ULL;
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBULL;
    return value ^ (value >> 31);
}

// A game receives the same random stream regardless of which worker executes it.
inline uint64_t game_seed(uint64_t master_seed, uint64_t game_index) noexcept {
    return mix64(master_seed ^ mix64(game_index));
}

} // namespace checkers::training_rng
