#pragma once

#include "types.hpp"

#include <cstdint>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace checkers {

// Bitboard masks for 32-square English Draughts board:
// Row 0 (Black back rank): bits  0..3  (PDN  1..4)
// Row 1:                   bits  4..7  (PDN  5..8)
// Row 2:                   bits  8..11 (PDN  9..12)
// Row 3:                   bits 12..15 (PDN 13..16)
// Row 4:                   bits 16..19 (PDN 17..20)
// Row 5:                   bits 20..23 (PDN 21..24)
// Row 6:                   bits 24..27 (PDN 25..28)
// Row 7 (White back rank): bits 28..31 (PDN 29..32)

constexpr Bitboard BB_ALL        = 0xFFFFFFFFu;
constexpr Bitboard BB_RANK_0     = 0x0000000Fu; // Black back rank (sq 1..4)
constexpr Bitboard BB_RANK_1     = 0x000000F0u; // sq 5..8
constexpr Bitboard BB_RANK_2     = 0x00000F00u; // sq 9..12
constexpr Bitboard BB_RANK_3     = 0x0000F000u; // sq 13..16
constexpr Bitboard BB_RANK_4     = 0x000F0000u; // sq 17..20
constexpr Bitboard BB_RANK_5     = 0x00F00000u; // sq 21..24
constexpr Bitboard BB_RANK_6     = 0x0F000000u; // sq 25..28
constexpr Bitboard BB_RANK_7     = 0xF0000000u; // White back rank (sq 29..32)

constexpr Bitboard BB_BLACK_START = 0x00000FFFu; // sq 1..12
constexpr Bitboard BB_WHITE_START = 0xFFF00000u; // sq 21..32

constexpr Bitboard BB_EVEN_ROWS  = 0x0F0F0F0Fu; // rows 0,2,4,6
constexpr Bitboard BB_ODD_ROWS   = 0xF0F0F0F0u; // rows 1,3,5,7

// Directional shift masks (exact 32-bit checkers bitboard shifts)
constexpr Bitboard MASK_DL_EVEN  = 0x0F0F0F0Fu; // +4 (all squares on rows 0,2,4,6)
constexpr Bitboard MASK_DL_ODD   = 0x00E0E0E0u; // +3 (cols 2,4,6 on rows 1,3,5)
constexpr Bitboard MASK_DR_EVEN  = 0x07070707u; // +5 (cols 1,3,5 on rows 0,2,4,6)
constexpr Bitboard MASK_DR_ODD   = 0x00F0F0F0u; // +4 (all squares on rows 1,3,5)

constexpr Bitboard MASK_UL_EVEN  = 0x0F0F0F00u; // -4 (all squares on rows 2,4,6)
constexpr Bitboard MASK_UL_ODD   = 0xE0E0E0E0u; // -5 (cols 2,4,6 on rows 1,3,5,7)
constexpr Bitboard MASK_UR_EVEN  = 0x07070700u; // -3 (cols 1,3,5 on rows 2,4,6)
constexpr Bitboard MASK_UR_ODD   = 0xF0F0F0F0u; // -4 (all squares on rows 1,3,5,7)

constexpr Bitboard BB_INNER_CENTER = (1u << 13) | (1u << 14) | (1u << 17) | (1u << 18); // sq 14,15,18,19
constexpr Bitboard BB_OUTER_CENTER = (1u << 9) | (1u << 10) | (1u << 12) | (1u << 15) |
                                     (1u << 16) | (1u << 19) | (1u << 21) | (1u << 22); // sq 10,11,13,16,17,20,22,23
constexpr Bitboard BB_EDGES        = (1u << 3) | (1u << 4) | (1u << 11) | (1u << 12) |
                                     (1u << 19) | (1u << 20) | (1u << 27) | (1u << 28); // side edges

constexpr Bitboard sq_bb(Square s) { return 1u << s; }
constexpr Square flip_sq(Square s) { return static_cast<Square>(31u - s); }

inline int popcount(Bitboard bb) {
#if defined(_MSC_VER)
    return static_cast<int>(__popcnt(bb));
#else
    return __builtin_popcount(bb);
#endif
}

inline Square lsb(Bitboard bb) {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, bb);
    return static_cast<Square>(idx);
#else
    return static_cast<Square>(__builtin_ctz(bb));
#endif
}

inline Square pop_lsb(Bitboard& bb) {
    Square s = lsb(bb);
    bb &= bb - 1u;
    return s;
}

// 180-degree board rotation (exact color symmetry: bit i <-> bit 31-i)
inline Bitboard flip_bb(Bitboard x) {
    x = ((x & 0x55555555u) << 1) | ((x >> 1) & 0x55555555u);
    x = ((x & 0x33333333u) << 2) | ((x >> 2) & 0x33333333u);
    x = ((x & 0x0F0F0F0Fu) << 4) | ((x >> 4) & 0x0F0F0F0Fu);
    x = ((x & 0x00FF00FFu) << 8) | ((x >> 8) & 0x00FF00FFu);
    return (x << 16) | (x >> 16);
}

// Parallel diagonal shifts
constexpr Bitboard shift_dl(Bitboard bb) {
    return ((bb & MASK_DL_EVEN) << 4) | ((bb & MASK_DL_ODD) << 3);
}
constexpr Bitboard shift_dr(Bitboard bb) {
    return ((bb & MASK_DR_EVEN) << 5) | ((bb & MASK_DR_ODD) << 4);
}
constexpr Bitboard shift_ul(Bitboard bb) {
    return ((bb & MASK_UL_EVEN) >> 4) | ((bb & MASK_UL_ODD) >> 5);
}
constexpr Bitboard shift_ur(Bitboard bb) {
    return ((bb & MASK_UR_EVEN) >> 3) | ((bb & MASK_UR_ODD) >> 4);
}

// All forward (Black) / backward (White) 1-step destinations
constexpr Bitboard step_down(Bitboard bb) { return shift_dl(bb) | shift_dr(bb); }
constexpr Bitboard step_up(Bitboard bb)   { return shift_ul(bb) | shift_ur(bb); }
constexpr Bitboard step_all(Bitboard bb)  { return step_down(bb) | step_up(bb); }

namespace bb {

// Precomputed tables:
// Direction order: 0=DL, 1=DR, 2=UL, 3=UR
extern int8_t STEP[32][4];
extern int8_t JUMP_MID[32][4];
extern int8_t JUMP_DST[32][4];
extern uint8_t SQ_ROW[32]; // 0..7
extern uint8_t SQ_COL[32]; // 0..7
extern Bitboard ADJ_MASK[32];

void init();

} // namespace bb

} // namespace checkers
