#pragma once

#include "types.hpp"
#include <cstdint>

namespace checkers {
namespace zobrist {

extern uint64_t PIECE_KEY[COLOR_NB][PIECE_TYPE_NB][SQUARE_NB];
extern uint64_t SIDE_KEY;

void init();

} // namespace zobrist
} // namespace checkers
