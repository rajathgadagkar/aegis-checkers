#pragma once

#include "board.hpp"
#include "types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace checkers {
namespace nnue {

// Architectures supported:
//   AEGISCK2 (v2.0+): (128 -> 256)x2 -> 8 SCReLU quantized int16/int32 (~73 KB)
//   AEGISCK1 (v1.0):  (128 -> 128)x2 -> 8 SCReLU quantized int16/int32 (~37 KB)
constexpr int INPUT_SIZE      = 128;
constexpr int MAX_HIDDEN_SIZE = 256;
constexpr int HIDDEN_SIZE     = 256; // default for new AEGISCK2 networks
constexpr int NUM_BUCKETS     = 8;
constexpr int QA = 255;
constexpr int QB = 64;
constexpr int SCALE = 400;

struct alignas(64) Network {
    int hidden_size = HIDDEN_SIZE; // 128 (AEGISCK1) or 256 (AEGISCK2)
    int16_t ft_weights[INPUT_SIZE][MAX_HIDDEN_SIZE]{};
    int16_t ft_bias[MAX_HIDDEN_SIZE]{};
    int16_t out_weights[NUM_BUCKETS][2 * MAX_HIDDEN_SIZE]{};
    int16_t out_bias[NUM_BUCKETS]{};
};

bool load_network(const std::string& path, bool silent = false);
bool save_network(const std::string& path, const Network& net);
void set_enabled(bool enabled);
bool is_enabled();
bool is_loaded();
int loaded_hidden_size();
std::string loaded_path();

// SIMD-accelerated (AVX2 / ARM NEON / scalar) dual-perspective SCReLU inference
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
