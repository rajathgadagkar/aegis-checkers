#include "movegen.hpp"
#include "bitboard.hpp"

namespace checkers {

bool has_captures(const Board& b) {
    const Bitboard empty = b.empty();
    const Color us = b.side_to_move();
    const Bitboard enemy = b.pieces(~us);

    if (us == BLACK) {
        const Bitboard bp = b.bp();
        const Bitboard bk = bp & b.kings();
        // Downward jumps: DL (inv=UR) and DR (inv=UL)
        Bitboard m = shift_ur(empty) & enemy;
        if (shift_ur(m) & bp) return true;
        m = shift_ul(empty) & enemy;
        if (shift_ul(m) & bp) return true;
        // Upward jumps (kings only): UL (inv=DR) and UR (inv=DL)
        if (bk) {
            m = shift_dr(empty) & enemy;
            if (shift_dr(m) & bk) return true;
            m = shift_dl(empty) & enemy;
            if (shift_dl(m) & bk) return true;
        }
    } else {
        const Bitboard wp = b.wp();
        const Bitboard wk = wp & b.kings();
        // Upward jumps: UL (inv=DR) and UR (inv=DL)
        Bitboard m = shift_dr(empty) & enemy;
        if (shift_dr(m) & wp) return true;
        m = shift_dl(empty) & enemy;
        if (shift_dl(m) & wp) return true;
        // Downward jumps (kings only): DL (inv=UR) and DR (inv=UL)
        if (wk) {
            m = shift_ur(empty) & enemy;
            if (shift_ur(m) & wk) return true;
            m = shift_ul(empty) & enemy;
            if (shift_ul(m) & wk) return true;
        }
    }
    return false;
}


// O(1) quiet-move availability test. The reverse shifts map empty landing
// squares back to their possible source squares, matching generate_quiets().
bool has_quiet_moves(const Board& b) {
    const Color us = b.side_to_move();
    const Bitboard empty = b.empty();
    const Bitboard men = b.men(us);
    const Bitboard kings = b.kings_of(us);

    const Bitboard forward_sources = (us == BLACK)
        ? (shift_ur(empty) | shift_ul(empty))
        : (shift_dr(empty) | shift_dl(empty));
    if (men & forward_sources) return true;

    const Bitboard all_king_sources =
        shift_ur(empty) | shift_ul(empty) |
        shift_dr(empty) | shift_dl(empty);
    return (kings & all_king_sources) != 0;
}

namespace {

void extend_jump(Square start_sq, Square cur_sq, bool is_king, Color us,
                 Bitboard enemy_rem, Bitboard empty_bb,
                 Bitboard captured_mask, uint8_t path_len, uint8_t path[12],
                 MoveList& list) {
    const int dir_start = is_king ? 0 : (us == BLACK ? 0 : 2);
    const int dir_end   = is_king ? 4 : (us == BLACK ? 2 : 4);
    const Bitboard promo_rank = (us == BLACK) ? BB_RANK_7 : BB_RANK_0;

    bool found_further = false;

    for (int d = dir_start; d < dir_end; ++d) {
        int8_t mid = bb::JUMP_MID[cur_sq][d];
        if (mid < 0) continue;
        Bitboard mid_bb = sq_bb(static_cast<Square>(mid));
        if (!(enemy_rem & mid_bb)) continue;

        int8_t dst = bb::JUMP_DST[cur_sq][d];
        Bitboard dst_bb = sq_bb(static_cast<Square>(dst));
        if (!(empty_bb & dst_bb)) continue;

        found_further = true;
        Square dst_sq = static_cast<Square>(dst);
        path[path_len] = dst_sq;
        Bitboard next_cap = captured_mask | mid_bb;

        // Standard English Draughts rule: crowning immediately ends the turn
        bool promoted = (!is_king) && ((dst_bb & promo_rank) != 0);
        if (promoted || path_len + 1 >= 12) {
            Move m;
            m.from = start_sq;
            m.to = dst_sq;
            m.path_len = static_cast<uint8_t>(path_len + 1);
            m.flags = static_cast<uint8_t>(FLAG_CAPTURE | (promoted ? FLAG_PROMO : 0));
            m.captured = next_cap;
            for (uint8_t i = 0; i < m.path_len; ++i) m.path[i] = path[i];
            list.push(m);
        } else {
            // Note: enemy_rem removes mid_bb (cannot jump same piece twice);
            // empty_bb stays with start_sq vacated so a king can complete a 4-jump diamond
            extend_jump(start_sq, dst_sq, is_king, us,
                        enemy_rem ^ mid_bb, empty_bb,
                        next_cap, static_cast<uint8_t>(path_len + 1), path, list);
        }
    }

    if (!found_further && path_len > 0) {
        Move m;
        m.from = start_sq;
        m.to = cur_sq;
        m.path_len = path_len;
        m.flags = FLAG_CAPTURE;
        m.captured = captured_mask;
        for (uint8_t i = 0; i < path_len; ++i) m.path[i] = path[i];
        list.push(m);
    }
}

} // namespace

void generate_captures(const Board& b, MoveList& list) {
    list.clear();
    const Color us = b.side_to_move();
    const Bitboard us_bb = b.pieces(us);
    const Bitboard enemy = b.pieces(~us);
    const Bitboard empty = b.empty();
    const Bitboard kings = b.kings();

    // Find only pieces that actually have at least one legal jump
    Bitboard jumpers = 0;
    if (us == BLACK) {
        const Bitboard bk = us_bb & kings;
        jumpers |= shift_ur(shift_ur(empty) & enemy) & us_bb; // DL jump
        jumpers |= shift_ul(shift_ul(empty) & enemy) & us_bb; // DR jump
        if (bk) {
            jumpers |= shift_dr(shift_dr(empty) & enemy) & bk; // UL jump
            jumpers |= shift_dl(shift_dl(empty) & enemy) & bk; // UR jump
        }
    } else {
        const Bitboard wk = us_bb & kings;
        jumpers |= shift_dr(shift_dr(empty) & enemy) & us_bb; // UL jump
        jumpers |= shift_dl(shift_dl(empty) & enemy) & us_bb; // UR jump
        if (wk) {
            jumpers |= shift_ur(shift_ur(empty) & enemy) & wk; // DL jump
            jumpers |= shift_ul(shift_ul(empty) & enemy) & wk; // DR jump
        }
    }

    uint8_t path[12] = {};
    while (jumpers) {
        Square s = pop_lsb(jumpers);
        bool is_king = (kings & sq_bb(s)) != 0;
        // Vacate starting square so a king can return to it in a 4-jump diamond
        extend_jump(s, s, is_king, us, enemy, empty | sq_bb(s), 0, 0, path, list);
    }
}

void generate_quiets(const Board& b, MoveList& list) {
    list.clear();
    const Color us = b.side_to_move();
    const Bitboard us_bb = b.pieces(us);
    const Bitboard empty = b.empty();
    const Bitboard kings = b.kings();

    auto emit_dir = [&](Bitboard movers, int dir, bool check_promo, Bitboard promo_rank) {
        while (movers) {
            Square from = pop_lsb(movers);
            Square to = static_cast<Square>(bb::STEP[from][dir]);
            bool promo = check_promo && ((sq_bb(to) & promo_rank) != 0);
            list.emplace_quiet(from, to, promo);
        }
    };

    if (us == BLACK) {
        const Bitboard bm = us_bb & ~kings;
        const Bitboard bk = us_bb & kings;
        // Men moving down: DL (dir 0, inv=UR) and DR (dir 1, inv=UL)
        emit_dir(shift_ur(empty) & bm, 0, true, BB_RANK_7);
        emit_dir(shift_ul(empty) & bm, 1, true, BB_RANK_7);
        // Kings moving in all 4 directions
        if (bk) {
            emit_dir(shift_ur(empty) & bk, 0, false, 0);
            emit_dir(shift_ul(empty) & bk, 1, false, 0);
            emit_dir(shift_dr(empty) & bk, 2, false, 0);
            emit_dir(shift_dl(empty) & bk, 3, false, 0);
        }
    } else {
        const Bitboard wm = us_bb & ~kings;
        const Bitboard wk = us_bb & kings;
        // Men moving up: UL (dir 2, inv=DR) and UR (dir 3, inv=DL)
        emit_dir(shift_dr(empty) & wm, 2, true, BB_RANK_0);
        emit_dir(shift_dl(empty) & wm, 3, true, BB_RANK_0);
        // Kings moving in all 4 directions
        if (wk) {
            emit_dir(shift_ur(empty) & wk, 0, false, 0);
            emit_dir(shift_ul(empty) & wk, 1, false, 0);
            emit_dir(shift_dr(empty) & wk, 2, false, 0);
            emit_dir(shift_dl(empty) & wk, 3, false, 0);
        }
    }
}

void generate_moves(const Board& b, MoveList& list) {
    if (has_captures(b)) {
        generate_captures(b, list);
    } else {
        generate_quiets(b, list);
    }
}

uint64_t perft(Board& b, int depth) {
    if (depth <= 0) return 1;
    MoveList list;
    generate_moves(b, list);
    if (depth == 1) return static_cast<uint64_t>(list.count);

    uint64_t nodes = 0;
    for (int i = 0; i < list.count; ++i) {
        b.make_move(list[i]);
        nodes += perft(b, depth - 1);
        b.unmake_move();
    }
    return nodes;
}

} // namespace checkers
