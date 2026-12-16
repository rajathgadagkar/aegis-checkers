#include "bitboard.hpp"

namespace checkers {
namespace bb {

int8_t STEP[32][4];
int8_t JUMP_MID[32][4];
int8_t JUMP_DST[32][4];
uint8_t SQ_ROW[32];
uint8_t SQ_COL[32];
Bitboard ADJ_MASK[32];

static int8_t rc_to_sq(int r, int c) {
    if (r < 0 || r >= 8 || c < 0 || c >= 8) return -1;
    if (((r + c) & 1) == 0) return -1; // light square
    return static_cast<int8_t>(r * 4 + (c / 2));
}

void init() {
    static bool initialized = false;
    if (initialized) return;
    initialized = true;

    constexpr int dr[4] = { +1, +1, -1, -1 }; // DL, DR, UL, UR
    constexpr int dc[4] = { -1, +1, -1, +1 };

    for (int s = 0; s < 32; ++s) {
        int r = s / 4;
        int c = (s % 4) * 2 + ((r & 1) == 0 ? 1 : 0);
        SQ_ROW[s] = static_cast<uint8_t>(r);
        SQ_COL[s] = static_cast<uint8_t>(c);
        ADJ_MASK[s] = 0;

        for (int d = 0; d < 4; ++d) {
            int8_t mid = rc_to_sq(r + dr[d], c + dc[d]);
            int8_t dst = rc_to_sq(r + 2 * dr[d], c + 2 * dc[d]);
            STEP[s][d] = mid;
            JUMP_MID[s][d] = (dst >= 0) ? mid : -1;
            JUMP_DST[s][d] = dst;
            if (mid >= 0) {
                ADJ_MASK[s] |= sq_bb(static_cast<Square>(mid));
            }
        }
    }
}

} // namespace bb
} // namespace checkers
