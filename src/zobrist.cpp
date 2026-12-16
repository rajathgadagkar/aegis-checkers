#include "zobrist.hpp"

namespace checkers {
namespace zobrist {

uint64_t PIECE_KEY[COLOR_NB][PIECE_TYPE_NB][SQUARE_NB];
uint64_t SIDE_KEY = 0;

static uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

void init() {
    static bool initialized = false;
    if (initialized) return;
    initialized = true;

    uint64_t seed = 0xAE615C4EC4E25001ULL;
    for (int c = 0; c < COLOR_NB; ++c) {
        for (int pt = 0; pt < PIECE_TYPE_NB; ++pt) {
            for (int sq = 0; sq < SQUARE_NB; ++sq) {
                PIECE_KEY[c][pt][sq] = splitmix64(seed);
            }
        }
    }
    SIDE_KEY = splitmix64(seed);
}

} // namespace zobrist
} // namespace checkers
