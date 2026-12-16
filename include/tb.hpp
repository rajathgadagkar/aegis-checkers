#pragma once

#include "board.hpp"
#include "types.hpp"

#include <cstdint>
#include <string>

namespace checkers {
namespace tb {

enum WDL : uint8_t {
    WDL_UNKNOWN = 0,
    WDL_LOSS    = 1,
    WDL_DRAW    = 2,
    WDL_WIN     = 3
};

struct SliceStats {
    int total_slices = 0;
    int max_pieces = 0;
    uint64_t total_positions = 0;
    uint64_t wins = 0;
    uint64_t draws = 0;
    uint64_t losses = 0;
};

// Initialize combinatorial tables and build built-in 2..3-piece exact TB in memory.
// Optionally auto-loads a larger .tb file if present.
void init();

// Generate exact retrograde WDL tablebases up to max_pieces (2..6) in memory.
// Uses `threads` worker threads for slice iteration.
bool generate(int max_pieces, int threads = 1, bool verbose = false);

// Save/load compressed AEGISTB1 binary tablebase file
bool save(const std::string& path);
bool load(const std::string& path);

// Maximum piece count currently loaded in memory
int max_pieces();

// Probe exact WDL for side to move in `b` (returns WDL_UNKNOWN if > max_pieces or unavailable)
WDL probe(const Board& b);

// Probe exact WDL for a canonical Black-to-move bitboard position
WDL probe_raw(Bitboard bp, Bitboard wp, Bitboard kings);

// Convert WDL to search score (from side-to-move perspective)
inline int wdl_to_score(WDL wdl, int ply) {
    if (wdl == WDL_WIN)  return SCORE_TB_WIN - ply;
    if (wdl == WDL_LOSS) return -SCORE_TB_WIN + ply;
    return SCORE_DRAW;
}

SliceStats stats();

} // namespace tb
} // namespace checkers
