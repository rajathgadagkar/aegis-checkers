#pragma once

#include "board.hpp"
#include "types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace checkers {
namespace book {

struct BookEntry {
    Move move;
    uint16_t weight = 1;
    std::string opening_name;
};

void init();
void set_enabled(bool enabled);
bool is_enabled();
void set_best_move(bool best_only);
bool best_move_only();

// Probe built-in grandmaster 3-move ballot & classical checkers opening book
bool probe(const Board& b, Move& out_move, uint64_t rng_seed = 0);

// Detect classical opening name for a move sequence or current position
std::string opening_name(const Board& b);

size_t position_count();

} // namespace book
} // namespace checkers
