#pragma once

#include <cstdint>
#include <string>

namespace checkers {

enum Color : uint8_t {
    BLACK = 0, // Moves first, starts on squares 1..12 (bits 0..11), advances toward 29..32
    WHITE = 1, // Moves second, starts on squares 21..32 (bits 20..31), advances toward 1..4
    COLOR_NB = 2
};

constexpr Color operator~(Color c) {
    return static_cast<Color>(static_cast<uint8_t>(c) ^ 1u);
}

enum PieceType : uint8_t {
    MAN = 0,
    KING = 1,
    PIECE_TYPE_NB = 2
};

using Square = uint8_t; // 0..31 (PDN squares 1..32)
using Bitboard = uint32_t;

constexpr Square SQ_NONE = 32;
constexpr int SQUARE_NB = 32;

constexpr int MAX_PLY = 128;
constexpr int MAX_MOVES = 64;

constexpr int SCORE_INF = 32000;
constexpr int SCORE_WIN = 30000;
constexpr int SCORE_WIN_IN_MAX = SCORE_WIN - MAX_PLY;
constexpr int SCORE_TB_WIN = 25000;
constexpr int SCORE_TB_WIN_IN_MAX = SCORE_TB_WIN - MAX_PLY;
constexpr int SCORE_DRAW = 0;
constexpr int SCORE_NONE = -32001;

constexpr uint8_t FLAG_CAPTURE = 1u;
constexpr uint8_t FLAG_PROMO   = 2u;

struct Move {
    uint8_t from = 0;
    uint8_t to = 0;
    uint8_t path_len = 0; // 0 for quiet move, >=1 for captures (number of hops)
    uint8_t flags = 0;
    uint32_t captured = 0; // bitmask of captured enemy squares
    uint8_t path[12];      // landing squares for each hop (only valid for 0..path_len-1)

    constexpr bool is_null() const { return from == 0 && to == 0 && flags == 0 && captured == 0; }
    constexpr bool is_capture() const { return (flags & FLAG_CAPTURE) != 0; }
    constexpr bool is_promo() const { return (flags & FLAG_PROMO) != 0; }

    constexpr bool operator==(const Move& o) const {
        return from == o.from && to == o.to && flags == o.flags && captured == o.captured;
    }
    constexpr bool operator!=(const Move& o) const { return !(*this == o); }

    // 16-bit compact encoding for TT storage:
    // bits 0..4: from, bits 5..9: to, bit 10: is_capture, bits 11..15: 5-bit capture signature
    constexpr uint16_t packed() const {
        uint32_t sig = captured ^ (captured >> 5) ^ (captured >> 10) ^ (captured >> 15) ^ (captured >> 20) ^ (captured >> 25);
        return static_cast<uint16_t>(
            (static_cast<uint16_t>(from) & 31u) |
            ((static_cast<uint16_t>(to) & 31u) << 5) |
            ((is_capture() ? 1u : 0u) << 10) |
            ((static_cast<uint16_t>(sig) & 31u) << 11)
        );
    }

    static constexpr Move null_move() { return Move{}; }

    // Format in standard PDN notation: e.g., "11-15" or "11x18x25"
    std::string to_pdn() const {
        if (is_null()) return "none";
        if (!is_capture()) {
            return std::to_string(static_cast<int>(from) + 1) + "-" +
                   std::to_string(static_cast<int>(to) + 1);
        }
        std::string s = std::to_string(static_cast<int>(from) + 1);
        if (path_len > 0) {
            for (uint8_t i = 0; i < path_len; ++i) {
                s += "x";
                s += std::to_string(static_cast<int>(path[i]) + 1);
            }
        } else {
            s += "x" + std::to_string(static_cast<int>(to) + 1);
        }
        return s;
    }

    // Short PDN: "11-15" or "11x25"
    std::string to_short_pdn() const {
        if (is_null()) return "none";
        return std::to_string(static_cast<int>(from) + 1) +
               (is_capture() ? "x" : "-") +
               std::to_string(static_cast<int>(to) + 1);
    }
};

struct MoveList {
    Move moves[MAX_MOVES];
    int count = 0;

    void clear() { count = 0; }
    void push(const Move& m) {
        if (count < MAX_MOVES) {
            moves[count++] = m;
        }
    }
    inline void emplace_quiet(Square from, Square to, bool promo) {
        if (count < MAX_MOVES) {
            Move& m = moves[count++];
            m.from = from;
            m.to = to;
            m.path_len = 0;
            m.flags = promo ? FLAG_PROMO : 0;
            m.captured = 0;
        }
    }
    bool empty() const { return count == 0; }
    int size() const { return count; }
    Move& operator[](int i) { return moves[i]; }
    const Move& operator[](int i) const { return moves[i]; }
    Move* begin() { return moves; }
    Move* end() { return moves + count; }
    const Move* begin() const { return moves; }
    const Move* end() const { return moves + count; }
};

} // namespace checkers
