#include "board.hpp"
#include "movegen.hpp"
#include "zobrist.hpp"

#include <algorithm>
#include <cctype>
#include <sstream>
#include <vector>

namespace checkers {

Board::Board() {
    history_.reserve(static_cast<size_t>(MAX_HISTORY + MAX_PLY));
    set_startpos();
}

void Board::set_startpos() {
    bp_ = BB_BLACK_START;
    wp_ = BB_WHITE_START;
    kings_ = 0;
    side_ = BLACK;
    quiet_plies_ = 0;
    history_.clear();
    history_len_ = 0;
    repetition_floor_ = -1;
    recompute_hashes();
}

void Board::set_raw(Bitboard black_pieces, Bitboard white_pieces, Bitboard kings_bb,
                    Color side, int quiet_plies) {
    bp_ = black_pieces;
    wp_ = white_pieces;
    kings_ = kings_bb & (bp_ | wp_);
    side_ = side;
    quiet_plies_ = quiet_plies;
    history_.clear();
    history_len_ = 0;
    repetition_floor_ = -1;
    recompute_hashes();
}

void Board::recompute_hashes() {
    uint64_t h = 0;
    uint64_t mh = 0;
    uint64_t kh = 0;

    Bitboard bm = bp_ & ~kings_;
    Bitboard bk = bp_ & kings_;
    Bitboard wm = wp_ & ~kings_;
    Bitboard wk = wp_ & kings_;

    while (bm) {
        Square s = pop_lsb(bm);
        h  ^= zobrist::PIECE_KEY[BLACK][MAN][s];
        mh ^= zobrist::PIECE_KEY[BLACK][MAN][s];
    }
    while (bk) {
        Square s = pop_lsb(bk);
        h  ^= zobrist::PIECE_KEY[BLACK][KING][s];
        kh ^= zobrist::PIECE_KEY[BLACK][KING][s];
    }
    while (wm) {
        Square s = pop_lsb(wm);
        h  ^= zobrist::PIECE_KEY[WHITE][MAN][s];
        mh ^= zobrist::PIECE_KEY[WHITE][MAN][s];
    }
    while (wk) {
        Square s = pop_lsb(wk);
        h  ^= zobrist::PIECE_KEY[WHITE][KING][s];
        kh ^= zobrist::PIECE_KEY[WHITE][KING][s];
    }
    if (side_ == WHITE) {
        h ^= zobrist::SIDE_KEY;
    }

    hash_ = h;
    man_hash_ = mh;
    king_hash_ = kh;
}

bool Board::set_fen(const std::string& fen_raw) {
    // Standard PDN FEN format:
    // "B:W21,22,23,24,25,26,27,28,29,30,31,32:B1,2,3,4,5,6,7,8,9,10,11,12"
    // Optional trailing quiet_plies: "...:H0" or space-separated
    std::string fen = fen_raw;
    // Trim quotes & whitespace
    auto trim = [](std::string& s) {
        size_t a = 0;
        while (a < s.size() && (std::isspace(static_cast<unsigned char>(s[a])) || s[a] == '"')) ++a;
        size_t b = s.size();
        while (b > a && (std::isspace(static_cast<unsigned char>(s[b - 1])) || s[b - 1] == '"' || s[b - 1] == '.')) --b;
        s = s.substr(a, b - a);
    };
    trim(fen);
    if (fen.empty()) return false;

    // Split by ':'
    std::vector<std::string> parts;
    std::stringstream ss(fen);
    std::string tok;
    while (std::getline(ss, tok, ':')) {
        parts.push_back(tok);
    }
    if (parts.size() < 3) return false;

    Color s = BLACK;
    if (parts[0] == "B" || parts[0] == "b") s = BLACK;
    else if (parts[0] == "W" || parts[0] == "w") s = WHITE;
    else return false;

    Bitboard new_bp = 0;
    Bitboard new_wp = 0;
    Bitboard new_k = 0;
    int new_quiet = 0;

    for (size_t i = 1; i < parts.size(); ++i) {
        const std::string& p = parts[i];
        if (p.empty()) continue;
        char c0 = static_cast<char>(std::toupper(static_cast<unsigned char>(p[0])));
        if (c0 == 'H') {
            try {
                new_quiet = std::stoi(p.substr(1));
            } catch (...) {
                return false;
            }
            continue;
        }
        if (c0 != 'W' && c0 != 'B') return false;
        Color col = (c0 == 'B') ? BLACK : WHITE;

        std::string list = p.substr(1);
        if (list.empty()) continue;
        std::stringstream lss(list);
        std::string item;
        while (std::getline(lss, item, ',')) {
            if (item.empty()) continue;
            bool is_king = false;
            size_t pos = 0;
            if (item[0] == 'K' || item[0] == 'k') {
                is_king = true;
                pos = 1;
            }
            if (pos >= item.size()) return false;
            int sq_num = 0;
            try {
                sq_num = std::stoi(item.substr(pos));
            } catch (...) {
                return false;
            }
            if (sq_num < 1 || sq_num > 32) return false;
            Bitboard bit = sq_bb(static_cast<Square>(sq_num - 1));
            if ((new_bp | new_wp) & bit) return false; // overlapping pieces
            if (col == BLACK) new_bp |= bit;
            else new_wp |= bit;
            if (is_king) new_k |= bit;
        }
    }

    bp_ = new_bp;
    wp_ = new_wp;
    kings_ = new_k;
    side_ = s;
    quiet_plies_ = std::max(0, new_quiet);
    history_.clear();
    history_len_ = 0;
    repetition_floor_ = -1;
    recompute_hashes();
    return true;
}

std::string Board::to_fen() const {
    std::ostringstream oss;
    oss << (side_ == BLACK ? 'B' : 'W') << ":W";
    bool first = true;
    for (int s = 0; s < 32; ++s) {
        Bitboard b = sq_bb(static_cast<Square>(s));
        if (wp_ & b) {
            if (!first) oss << ',';
            first = false;
            if (kings_ & b) oss << 'K';
            oss << (s + 1);
        }
    }
    oss << ":B";
    first = true;
    for (int s = 0; s < 32; ++s) {
        Bitboard b = sq_bb(static_cast<Square>(s));
        if (bp_ & b) {
            if (!first) oss << ',';
            first = false;
            if (kings_ & b) oss << 'K';
            oss << (s + 1);
        }
    }
    if (quiet_plies_ > 0) {
        oss << ":H" << quiet_plies_;
    }
    return oss.str();
}

std::string Board::to_ascii() const {
    std::ostringstream oss;
    oss << "\n  +---+---+---+---+---+---+---+---+\n";
    for (int r = 0; r < 8; ++r) {
        oss << (8 - r) << " |";
        for (int c = 0; c < 8; ++c) {
            if (((r + c) & 1) == 0) {
                oss << " . |";
            } else {
                int s = r * 4 + (c / 2);
                Bitboard b = sq_bb(static_cast<Square>(s));
                char ch = ' ';
                if (bp_ & b) ch = (kings_ & b) ? 'B' : 'b';
                else if (wp_ & b) ch = (kings_ & b) ? 'W' : 'w';
                oss << ' ' << ch << " |";
            }
        }
        oss << "  " << (r * 4 + 1) << "-" << (r * 4 + 4) << "\n";
        oss << "  +---+---+---+---+---+---+---+---+\n";
    }
    oss << "    a   b   c   d   e   f   g   h\n";
    oss << "Side: " << (side_ == BLACK ? "Black (b/B)" : "White (w/W)")
        << " | Quiet plies: " << quiet_plies_
        << " | Hash: 0x" << std::hex << hash_ << std::dec << "\n";
    oss << "FEN: " << to_fen() << "\n";
    return oss.str();
}

void Board::make_move(const Move& m) {
    history_.push_back(UndoState{
        bp_, wp_, kings_, hash_, man_hash_, king_hash_, quiet_plies_, side_, repetition_floor_
    });
    history_len_ = static_cast<int>(history_.size());

    const Color us = side_;
    const Color them = ~side_;
    const Bitboard from_bb = sq_bb(m.from);
    const Bitboard to_bb = sq_bb(m.to);
    const bool was_king = (kings_ & from_bb) != 0;
    const bool becomes_king = was_king || m.is_promo();

    // Update piece bitboards and Zobrist hash incrementally
    Bitboard& us_bb = (us == BLACK) ? bp_ : wp_;
    Bitboard& them_bb = (us == BLACK) ? wp_ : bp_;

    us_bb ^= from_bb;
    us_bb |= to_bb;

    hash_ ^= zobrist::PIECE_KEY[us][was_king ? KING : MAN][m.from];
    hash_ ^= zobrist::PIECE_KEY[us][becomes_king ? KING : MAN][m.to];

    if (!was_king) {
        man_hash_ ^= zobrist::PIECE_KEY[us][MAN][m.from];
        if (!becomes_king) {
            man_hash_ ^= zobrist::PIECE_KEY[us][MAN][m.to];
        } else {
            king_hash_ ^= zobrist::PIECE_KEY[us][KING][m.to];
        }
    } else {
        king_hash_ ^= zobrist::PIECE_KEY[us][KING][m.from];
        king_hash_ ^= zobrist::PIECE_KEY[us][KING][m.to];
    }

    if (was_king) {
        kings_ ^= from_bb;
        kings_ |= to_bb;
    } else if (m.is_promo()) {
        kings_ |= to_bb;
    }

    if (m.captured) {
        Bitboard cap = m.captured;
        them_bb &= ~cap;
        Bitboard cap_kings = cap & kings_;
        Bitboard cap_men = cap & ~kings_;
        kings_ &= ~cap;

        while (cap_men) {
            Square s = pop_lsb(cap_men);
            hash_     ^= zobrist::PIECE_KEY[them][MAN][s];
            man_hash_ ^= zobrist::PIECE_KEY[them][MAN][s];
        }
        while (cap_kings) {
            Square s = pop_lsb(cap_kings);
            hash_      ^= zobrist::PIECE_KEY[them][KING][s];
            king_hash_ ^= zobrist::PIECE_KEY[them][KING][s];
        }
    }

    // 40-move rule resets on any man move or capture
    if (!was_king || m.captured) {
        quiet_plies_ = 0;
    } else {
        ++quiet_plies_;
    }

    side_ = them;
    hash_ ^= zobrist::SIDE_KEY;
}

void Board::unmake_move() {
    if (history_.empty()) return;
    const UndoState st = history_.back();
    history_.pop_back();
    history_len_ = static_cast<int>(history_.size());
    bp_ = st.bp;
    wp_ = st.wp;
    kings_ = st.kings;
    hash_ = st.hash;
    man_hash_ = st.man_hash;
    king_hash_ = st.king_hash;
    quiet_plies_ = st.quiet_plies;
    side_ = st.side;
    repetition_floor_ = st.repetition_floor;
}

void Board::make_null_move() {
    history_.push_back(UndoState{
        bp_, wp_, kings_, hash_, man_hash_, king_hash_, quiet_plies_, side_, repetition_floor_
    });
    history_len_ = static_cast<int>(history_.size());

    // The null-derived position and all earlier history are outside the
    // legal repetition timeline of this artificial search branch.
    repetition_floor_ = history_len_;

    side_ = ~side_;
    hash_ ^= zobrist::SIDE_KEY;
    quiet_plies_ = 0;
}

void Board::unmake_null_move() {
    unmake_move();
}

bool Board::is_repetition(int search_ply) const {
    if (quiet_plies_ < 4 || history_len_ < 4) return false;
    int lookback = std::min(quiet_plies_, history_len_);
    int count = 0;
    int search_start = history_len_ - search_ply;
    for (int i = history_len_ - 2; i >= history_len_ - lookback; i -= 2) {
        // Do not compare against positions before or at an artificial
        // null-move boundary. Repetitions after the boundary remain valid.
        if (i <= repetition_floor_) continue;

        if (history_[i].hash == hash_) {
            ++count;
            // Inside the search tree, 2-fold repetition is treated as a draw immediately
            if (i >= search_start || count >= 2) {
                return true;
            }
        }
    }
    return false;
}

bool Board::is_draw(bool rule40, int search_ply) const {
    if (rule40 && quiet_plies_ >= 80) return true;
    return is_repetition(search_ply);
}

bool Board::parse_move(const std::string& s, Move& out) const {
    MoveList list;
    generate_moves(*this, list);

    // Exact match on full PDN ("11x18x25" or "11-15")
    for (const Move& m : list) {
        if (m.to_pdn() == s) {
            out = m;
            return true;
        }
    }
    // Fallback match on short PDN ("11x25" or "11-15")
    for (const Move& m : list) {
        if (m.to_short_pdn() == s) {
            out = m;
            return true;
        }
    }
    return false;
}

} // namespace checkers
