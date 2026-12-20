#pragma once

#include "board.hpp"
#include "types.hpp"

#include <cstdint>

namespace checkers {

// O(1) bitboard check: does the side to move have any forced capture?
bool has_captures(const Board& b);

// O(1) bitboard check for an available non-capturing step. Use only after
// has_captures() is false when checking legal-move availability.
bool has_quiet_moves(const Board& b);

// Generate all legal moves (captures only if any capture exists, else quiet moves)
void generate_moves(const Board& b, MoveList& list);

// Generate only captures (empty if no captures)
void generate_captures(const Board& b, MoveList& list);

// Generate only quiet moves (assumes no captures exist)
void generate_quiets(const Board& b, MoveList& list);

// Exact Perft move-generation verification
uint64_t perft(Board& b, int depth);

} // namespace checkers
