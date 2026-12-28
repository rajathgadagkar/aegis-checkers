#pragma once

#include "board.hpp"
#include "types.hpp"

namespace checkers {
namespace eval {

// Internal heuristic exposed for focused regression tests. Inputs are normalized
// so the moving side advances toward rank 7 (Black's direction).
namespace detail {
int runaway_man_bonus(Bitboard my_men, Bitboard occupancy);
}

// Handcrafted tapered checkers evaluation from side-to-move perspective (in centipawns: 100 = 1 man)
int evaluate_hce(const Board& b);

// Top-level evaluation (uses NNUE when loaded & enabled, else HCE)
int evaluate(const Board& b);

// Quick material-only score for side to move
int material_balance(const Board& b);

} // namespace eval
} // namespace checkers
