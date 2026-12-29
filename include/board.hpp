#pragma once

#include "bitboard.hpp"
#include "types.hpp"

#include <vector>
#include <cstdint>
#include <string>

namespace checkers {

struct UndoState {
    Bitboard bp;
    Bitboard wp;
    Bitboard kings;
    uint64_t hash;
    uint64_t man_hash;
    uint64_t king_hash;
    int quiet_plies;
    Color side;
    int repetition_floor;
};

class Board {
public:
    // Initial undo-history reserve. The backing vector grows for long games.
    static constexpr int MAX_HISTORY = 512;

    Board();

    void set_startpos();
    bool set_fen(const std::string& fen);
    std::string to_fen() const;
    std::string to_ascii() const;

    void make_move(const Move& m);
    void unmake_move();
    void make_null_move();
    void unmake_null_move();

    // Accessors
    Bitboard bp() const { return bp_; }
    Bitboard wp() const { return wp_; }
    Bitboard kings() const { return kings_; }
    Bitboard occ() const { return bp_ | wp_; }
    Bitboard empty() const { return ~(bp_ | wp_); }

    Bitboard pieces(Color c) const { return c == BLACK ? bp_ : wp_; }
    Bitboard men(Color c) const { return pieces(c) & ~kings_; }
    Bitboard kings_of(Color c) const { return pieces(c) & kings_; }

    int piece_count() const { return popcount(bp_ | wp_); }
    int piece_count(Color c) const { return popcount(pieces(c)); }
    int man_count(Color c) const { return popcount(men(c)); }
    int king_count(Color c) const { return popcount(kings_of(c)); }

    Color side_to_move() const { return side_; }
    int quiet_plies() const { return quiet_plies_; }
    int game_ply() const { return history_len_; }
    uint64_t hash() const { return hash_; }
    uint64_t man_hash() const { return man_hash_; }
    uint64_t king_hash() const { return king_hash_; }

    // Repetition & draw detection
    bool is_repetition(int search_ply = 0) const;
    bool is_draw(bool rule40 = true, int search_ply = 0) const;

    // Direct state setup (for tablebase / testing)
    void set_raw(Bitboard black_pieces, Bitboard white_pieces, Bitboard kings_bb,
                 Color side, int quiet_plies = 0);

    // Parse PDN move string ("11-15", "11x18", "11x18x25") against legal moves
    bool parse_move(const std::string& s, Move& out) const;

    void recompute_hashes();

private:
    friend struct BoardTestAccess;

    Bitboard bp_ = 0;
    Bitboard wp_ = 0;
    Bitboard kings_ = 0;
    Color side_ = BLACK;
    int quiet_plies_ = 0;
    uint64_t hash_ = 0;
    uint64_t man_hash_ = 0;
    uint64_t king_hash_ = 0;

    std::vector<UndoState> history_;
    int history_len_ = 0;

    // History entries at or before this artificial null-move boundary
    // are excluded from repetition detection. -1 means no active boundary.
    int repetition_floor_ = -1;
};

} // namespace checkers
