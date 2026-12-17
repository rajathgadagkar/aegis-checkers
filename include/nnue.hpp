#pragma once

#include "board.hpp"
#include "types.hpp"

#include <cstdint>
#include <string>

namespace checkers {
namespace nnue {

// Architectures supported:
//   AEGISCK2 (v2.0+): (128 -> 256)x2 -> 8 SCReLU quantized int16/int32 (~73 KB)
//   AEGISCK1 (v1.0):  (128 -> 128)x2 -> 8 SCReLU quantized int16/int32 (~37 KB)
constexpr int INPUT_SIZE      = 128;
constexpr int MAX_HIDDEN_SIZE = 256;
constexpr int HIDDEN_SIZE     = 256;
constexpr int NUM_BUCKETS     = 8;
constexpr int QA = 255;
constexpr int QB = 64;
constexpr int SCALE = 400;

struct alignas(64) Network {
    alignas(64) int16_t ft_weights[INPUT_SIZE][MAX_HIDDEN_SIZE]{};
    alignas(64) int16_t ft_bias[MAX_HIDDEN_SIZE]{};
    alignas(64) int16_t out_weights[NUM_BUCKETS][2 * MAX_HIDDEN_SIZE]{};
    alignas(64) int16_t out_bias[NUM_BUCKETS]{};
    int hidden_size = HIDDEN_SIZE; // 128 (AEGISCK1) or 256 (AEGISCK2)
};

// Lazy incremental delta recorded at O(1) cost on make_move;
// only materialized if evaluate() is actually called on that subtree.
struct AccDelta {
    Color mover = BLACK;
    Square from = 0;
    Square to = 0;
    bool was_king = false;
    bool becomes_king = false;
    bool is_null = false;
    Bitboard cap_men = 0;
    Bitboard cap_kings = 0;
};

struct alignas(64) AccEntry {
    alignas(64) int16_t acc[COLOR_NB][MAX_HIDDEN_SIZE];
    AccDelta delta;
    int acc_src = 0;
    bool dirty = true;
};

struct AccumulatorStack {
    AccEntry entries[MAX_PLY + 2];

    // Full accumulator refresh at ply 0 (called once at root)
    void reset_root(const Board& b);

    // O(1) lazy dirty push before making move `m` at `ply` (records state for ply + 1)
    inline void push_move(int ply, const Board& b_before, const Move& m) {
        if (ply + 1 >= MAX_PLY + 2) return;
        AccEntry& child = entries[ply + 1];
        child.dirty = true;
        child.delta.is_null = false;
        child.delta.mover = b_before.side_to_move();
        child.delta.from = m.from;
        child.delta.to = m.to;
        child.delta.was_king = (b_before.kings() & sq_bb(m.from)) != 0;
        child.delta.becomes_king = child.delta.was_king || m.is_promo();
        child.delta.cap_men = m.captured & ~b_before.kings();
        child.delta.cap_kings = m.captured & b_before.kings();
    }

    // O(1) lazy dirty push for null move (board pieces unchanged)
    inline void push_null(int ply) {
        if (ply + 1 >= MAX_PLY + 2) return;
        AccEntry& child = entries[ply + 1];
        child.dirty = true;
        child.delta.is_null = true;
    }

    // Lazy refresh from nearest clean ancestor + SIMD SCReLU evaluation
    int evaluate(int ply, const Board& b);
};

bool load_network(const std::string& path, bool silent = false);
bool save_network(const std::string& path, const Network& net);
void set_enabled(bool enabled);
bool is_enabled();
bool is_loaded();
int loaded_hidden_size();
std::string loaded_path();
const Network* loaded_network(); // nullptr if none (used by trainer --init)

// Standalone full-refresh evaluation (for testing / CLI `d`)
int evaluate(const Board& b);

// Feature index helper (perspective p in {BLACK, WHITE})
inline int feature_index(Color perspective, Color piece_color, PieceType pt, Square sq) {
    Square rel_sq = (perspective == BLACK) ? sq : flip_sq(sq);
    int type_idx = ((piece_color == perspective) ? 0 : 2) + static_cast<int>(pt);
    return type_idx * 32 + static_cast<int>(rel_sq);
}

inline int output_bucket(int piece_count) {
    int b = (piece_count - 1) / 3;
    return b < 0 ? 0 : (b >= NUM_BUCKETS ? NUM_BUCKETS - 1 : b);
}

} // namespace nnue
} // namespace checkers
