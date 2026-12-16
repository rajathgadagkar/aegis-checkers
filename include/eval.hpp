#pragma once

#include "board.hpp"
#include "types.hpp"

namespace checkers {
namespace eval {

// Handcrafted tapered checkers evaluation from side-to-move perspective (in centipawns: 100 = 1 man)
int evaluate_hce(const Board& b);

// Top-level evaluation (uses NNUE when loaded & enabled, else HCE)
int evaluate(const Board& b);

// Quick material-only score for side to move
int material_balance(const Board& b);

} // namespace eval
} // namespace checkers
