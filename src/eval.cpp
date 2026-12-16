#include "eval.hpp"
#include "bitboard.hpp"
#include "nnue.hpp"

#include <algorithm>
#include <cstdlib>

namespace checkers {
namespace eval {

namespace {

// Tapered Piece-Square Tables (from Black's perspective, moving from row 0 -> row 7)
// White uses flip_sq(sq) = 31 - sq.
constexpr int MAN_PST_MG[32] = {
    // Row 0 (Black back rank: strong guard, especially 2 & 3 "Oreo")
     10,  18,  18,  12,
    // Row 1 (sq 5..8)
      4,   8,   8,   6,
    // Row 2 (sq 9..12)
      8,  14,  14,   6,
    // Row 3 (sq 13..16: strong center 14,15)
     10,  22,  22,  10,
    // Row 4 (sq 17..20: advanced center 18,19)
     14,  26,  26,  12,
    // Row 5 (sq 21..24: threatening promotion)
     20,  28,  28,  18,
    // Row 6 (sq 25..28: 1 step from king!)
     32,  38,  38,  30,
    // Row 7 (unused for men)
      0,   0,   0,   0
};

constexpr int MAN_PST_EG[32] = {
      0,   2,   2,   0,
      6,   8,   8,   6,
     14,  18,  18,  14,
     22,  28,  28,  22,
     34,  40,  40,  34,
     48,  54,  54,  48,
     68,  74,  74,  68,
      0,   0,   0,   0
};

// Kings love the main diagonal & center; dislike the edges and single corners (sq 4 & 29)
constexpr int KING_PST_MG[32] = {
     -6,  -4,  -4, -12,
     -4,   8,   6,  -4,
      0,  14,  14,  -2,
      4,  20,  20,   4,
      4,  20,  20,   4,
     -2,  14,  14,   0,
     -4,   6,   8,  -4,
    -12,  -4,  -4,  -6
};

constexpr int KING_PST_EG[32] = {
     -4,  -2,  -2, -10,
     -2,   8,   6,  -2,
      2,  14,  14,   0,
      4,  18,  18,   4,
      4,  18,  18,   4,
      0,  14,  14,   2,
     -2,   6,   8,  -2,
    -10,  -2,  -2,  -4
};

// Bitboard runaway-man detector (Black perspective: men on rank 6 or 5 with clear path to rank 7)
inline int count_runaway_men_black(Bitboard bm, Bitboard occ, Bitboard wp) {
    int bonus = 0;
    Bitboard empty = ~occ;

    // Men on rank 6 (bits 24..27): can step directly onto rank 7 (bits 28..31)
    Bitboard r6 = bm & BB_RANK_6;
    if (r6) {
        // Squares on rank 6 that have an empty promotion square in front
        Bitboard can_promo = (shift_ur(empty & BB_RANK_7) | shift_ul(empty & BB_RANK_7)) & r6;
        bonus += popcount(can_promo) * 42;
    }

    // Men on rank 5 (bits 20..23): clear 2-step path to rank 7 without enemy blocking
    Bitboard r5 = bm & BB_RANK_5;
    if (r5 && !(wp & (BB_RANK_6 | BB_RANK_7))) {
        Bitboard step1 = step_down(r5) & empty;
        Bitboard step2 = step_down(step1) & empty & BB_RANK_7;
        if (step2) {
            bonus += popcount(r5) * 24;
        }
    }
    return bonus;
}

inline int evaluate_color_structural(Bitboard my_men, Bitboard my_kings,
                                     Bitboard opp_men, Bitboard opp_kings,
                                     int& mg_out, int& eg_out) {
    // Evaluate from canonical Black perspective (moving down toward rank 7)
    const Bitboard my_all = my_men | my_kings;
    const Bitboard opp_all = opp_men | opp_kings;
    const Bitboard occ = my_all | opp_all;
    const Bitboard empty = ~occ;

    int mg = 0;
    int eg = 0;

    // 1. Back-rank defense (crucial while opponent still has men)
    if (opp_men) {
        Bitboard back = my_men & BB_RANK_0;
        int back_cnt = popcount(back);
        mg += back_cnt * 6;
        // Classic "Oreo" (squares 2 & 3 -> bits 1,2)
        if ((back & ((1u << 1) | (1u << 2))) == ((1u << 1) | (1u << 2))) {
            mg += 14;
        }
        // Classic "Bridge" (squares 1 & 3 -> bits 0,2)
        if ((back & ((1u << 0) | (1u << 2))) == ((1u << 0) | (1u << 2))) {
            mg += 12;
        }
        // Complete back rank fortress (bits 0,1,2)
        if ((back & 0x07u) == 0x07u) {
            mg += 10;
        }
    }

    // 2. Center control
    int inner_men = popcount(my_men & BB_INNER_CENTER);
    int inner_k   = popcount(my_kings & BB_INNER_CENTER);
    int outer_men = popcount(my_men & BB_OUTER_CENTER);
    mg += inner_men * 8 + inner_k * 10 + outer_men * 3;
    eg += inner_k * 8 + inner_men * 4;

    // 3. Mobility (number of distinct quiet landing squares)
    Bitboard man_moves  = step_down(my_men) & empty;
    Bitboard king_moves = step_all(my_kings) & empty;
    int mob = popcount(man_moves) * 3 + popcount(king_moves) * 5;
    mg += mob;
    eg += mob;

    // 4. Trapped / edge king penalty
    if (my_kings) {
        // Single corner trap (sq 4 = bit 3, sq 29 = bit 28)
        if (my_kings & (1u << 3)) {
            if (!(step_all(1u << 3) & empty)) { mg -= 28; eg -= 35; }
        }
        if (my_kings & (1u << 28)) {
            if (!(step_all(1u << 28) & empty)) { mg -= 28; eg -= 35; }
        }
    }

    // 5. Runaway men
    int runaway = count_runaway_men_black(my_men, occ, opp_all);
    mg += runaway / 2;
    eg += runaway;

    // 6. Balance (left vs right wing distribution of men prevents cramping)
    constexpr Bitboard LEFT_HALF  = 0x33333333u;
    constexpr Bitboard RIGHT_HALF = 0xCCCCCCCCu;
    int balance = std::abs(popcount(my_men & LEFT_HALF) - popcount(my_men & RIGHT_HALF));
    mg -= balance * 2;

    mg_out = mg;
    eg_out = eg;
    return 0;
}

} // namespace

int material_balance(const Board& b) {
    const Color us = b.side_to_move();
    const Color them = ~us;
    int us_mat = b.man_count(us) * 100 + b.king_count(us) * 175;
    int th_mat = b.man_count(them) * 100 + b.king_count(them) * 175;
    return us_mat - th_mat;
}

int evaluate_hce(const Board& b) {
    const Bitboard bm = b.men(BLACK);
    const Bitboard bk = b.kings_of(BLACK);
    const Bitboard wm = b.men(WHITE);
    const Bitboard wk = b.kings_of(WHITE);

    const int n_bm = popcount(bm);
    const int n_bk = popcount(bk);
    const int n_wm = popcount(wm);
    const int n_wk = popcount(wk);

    const int total_pieces = n_bm + n_bk + n_wm + n_wk;
    if (n_bm + n_bk == 0) return b.side_to_move() == BLACK ? -SCORE_WIN : SCORE_WIN;
    if (n_wm + n_wk == 0) return b.side_to_move() == WHITE ? -SCORE_WIN : SCORE_WIN;

    // Tapered phase: 24 in opening -> 0 in endgame
    int phase = std::min(24, std::max(0, total_pieces));

    int mg = 0;
    int eg = 0;

    // Material (Black - White)
    mg += (n_bm - n_wm) * 100 + (n_bk - n_wk) * 165;
    eg += (n_bm - n_wm) * 108 + (n_bk - n_wk) * 185;

    // Piece-Square Tables
    Bitboard bb_tmp = bm;
    while (bb_tmp) {
        Square s = pop_lsb(bb_tmp);
        mg += MAN_PST_MG[s];
        eg += MAN_PST_EG[s];
    }
    bb_tmp = bk;
    while (bb_tmp) {
        Square s = pop_lsb(bb_tmp);
        mg += KING_PST_MG[s];
        eg += KING_PST_EG[s];
    }
    bb_tmp = wm;
    while (bb_tmp) {
        Square s = flip_sq(pop_lsb(bb_tmp));
        mg -= MAN_PST_MG[s];
        eg -= MAN_PST_EG[s];
    }
    bb_tmp = wk;
    while (bb_tmp) {
        Square s = flip_sq(pop_lsb(bb_tmp));
        mg -= KING_PST_MG[s];
        eg -= KING_PST_EG[s];
    }

    // Structural evaluation (using exact 180-deg flip for White)
    int b_mg = 0, b_eg = 0, w_mg = 0, w_eg = 0;
    evaluate_color_structural(bm, bk, wm, wk, b_mg, b_eg);
    evaluate_color_structural(flip_bb(wm), flip_bb(wk), flip_bb(bm), flip_bb(bk), w_mg, w_eg);
    mg += (b_mg - w_mg);
    eg += (b_eg - w_eg);

    // Exchange bonus: when ahead in material, trading pieces makes the win easier
    int mat_diff = (n_bm * 100 + n_bk * 175) - (n_wm * 100 + n_wk * 175);
    if (mat_diff > 50) {
        eg += (24 - total_pieces) * 3;
    } else if (mat_diff < -50) {
        eg -= (24 - total_pieces) * 3;
    }

    // Endgame king proximity mop-up when ahead in kings
    if (total_pieces <= 8 && std::abs(mat_diff) >= 100) {
        Bitboard strong_k = (mat_diff > 0) ? bk : wk;
        Bitboard weak_all = (mat_diff > 0) ? (wm | wk) : (bm | bk);
        int dist_sum = 0;
        Bitboard sk = strong_k;
        while (sk) {
            Square s1 = pop_lsb(sk);
            Bitboard wa = weak_all;
            int min_d = 16;
            while (wa) {
                Square s2 = pop_lsb(wa);
                int d = std::abs(static_cast<int>(bb::SQ_ROW[s1]) - static_cast<int>(bb::SQ_ROW[s2])) +
                        std::abs(static_cast<int>(bb::SQ_COL[s1]) - static_cast<int>(bb::SQ_COL[s2]));
                if (d < min_d) min_d = d;
            }
            dist_sum += (14 - min_d);
        }
        eg += (mat_diff > 0 ? dist_sum * 4 : -dist_sum * 4);
    }

    // Tempo bonus for side to move
    int score_black = (mg * phase + eg * (24 - phase)) / 24;
    int score = (b.side_to_move() == BLACK) ? score_black : -score_black;
    score += 6; // small tempo bonus

    // 40-move rule dampening
    if (b.quiet_plies() >= 30) {
        int scale = std::max(10, 80 - b.quiet_plies());
        score = (score * scale) / 50;
    }

    return score;
}

int evaluate(const Board& b) {
    if (nnue::is_enabled() && nnue::is_loaded()) {
        int score = nnue::evaluate(b);
        if (b.quiet_plies() >= 30) {
            int scale = std::max(10, 80 - b.quiet_plies());
            score = (score * scale) / 50;
        }
        return score;
    }
    return evaluate_hce(b);
}

} // namespace eval
} // namespace checkers
