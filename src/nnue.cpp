#include "nnue.hpp"
#include "bitboard.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace checkers {
namespace nnue {

namespace {

std::unique_ptr<Network> g_net;
bool g_enabled = true;
std::string g_path;

inline void add_feature(int16_t* acc, const int16_t* w) {
#if defined(__AVX2__)
    for (int i = 0; i < HIDDEN_SIZE; i += 16) {
        __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
        __m256i b = _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i));
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + i), _mm256_add_epi16(a, b));
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    for (int i = 0; i < HIDDEN_SIZE; i += 8) {
        int16x8_t a = vld1q_s16(acc + i);
        int16x8_t b = vld1q_s16(w + i);
        vst1q_s16(acc + i, vaddq_s16(a, b));
    }
#else
    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        acc[i] = static_cast<int16_t>(acc[i] + w[i]);
    }
#endif
}

inline int32_t screlu_dot(const int16_t* acc, const int16_t* w) {
#if defined(__AVX2__)
    const __m256i zero = _mm256_setzero_si256();
    const __m256i qa   = _mm256_set1_epi16(static_cast<int16_t>(QA));
    __m256i sum32 = _mm256_setzero_si256();
    for (int i = 0; i < HIDDEN_SIZE; i += 16) {
        __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
        v = _mm256_min_epi16(_mm256_max_epi16(v, zero), qa);
        __m256i wt = _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i));
        __m256i vw = _mm256_mullo_epi16(v, wt); // max 255 * 127 = 32385 fits in int16 if |wt|<=127
        sum32 = _mm256_add_epi32(sum32, _mm256_madd_epi16(v, vw));
    }
    __m128i lo = _mm256_castsi256_si128(sum32);
    __m128i hi = _mm256_extracti128_si256(sum32, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
#elif defined(__ARM_NEON) || defined(__aarch64__)
    const int16x8_t zero = vdupq_n_s16(0);
    const int16x8_t qa   = vdupq_n_s16(static_cast<int16_t>(QA));
    int32x4_t sum0 = vdupq_n_s32(0);
    int32x4_t sum1 = vdupq_n_s32(0);
    for (int i = 0; i < HIDDEN_SIZE; i += 8) {
        int16x8_t v  = vminq_s16(vmaxq_s16(vld1q_s16(acc + i), zero), qa);
        int16x8_t wt = vld1q_s16(w + i);
        int16x8_t vw = vmulq_s16(v, wt);
        sum0 = vmlal_s16(sum0, vget_low_s16(v), vget_low_s16(vw));
        sum1 = vmlal_s16(sum1, vget_high_s16(v), vget_high_s16(vw));
    }
    int32x4_t tot = vaddq_s32(sum0, sum1);
    return vgetq_lane_s32(tot, 0) + vgetq_lane_s32(tot, 1) +
           vgetq_lane_s32(tot, 2) + vgetq_lane_s32(tot, 3);
#else
    int32_t sum = 0;
    for (int i = 0; i < HIDDEN_SIZE; ++i) {
        int32_t v = acc[i];
        if (v < 0) v = 0;
        else if (v > QA) v = QA;
        sum += v * v * static_cast<int32_t>(w[i]);
    }
    return sum;
#endif
}

} // namespace

bool load_network(const std::string& path, bool silent) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;

    char magic[8] = {};
    ifs.read(magic, 8);
    if (!ifs || std::memcmp(magic, "AEGISCK1", 8) != 0) {
        if (!silent) std::cerr << "info string Invalid NNUE header in " << path << "\n";
        return false;
    }

    uint16_t in_sz = 0, hid_sz = 0, buckets = 0;
    ifs.read(reinterpret_cast<char*>(&in_sz), 2);
    ifs.read(reinterpret_cast<char*>(&hid_sz), 2);
    ifs.read(reinterpret_cast<char*>(&buckets), 2);
    if (!ifs || in_sz != INPUT_SIZE || hid_sz != HIDDEN_SIZE || buckets != NUM_BUCKETS) {
        if (!silent) std::cerr << "info string Incompatible NNUE dimensions in " << path << "\n";
        return false;
    }

    auto net = std::make_unique<Network>();
    ifs.read(reinterpret_cast<char*>(net->ft_weights), sizeof(net->ft_weights));
    ifs.read(reinterpret_cast<char*>(net->ft_bias), sizeof(net->ft_bias));
    ifs.read(reinterpret_cast<char*>(net->out_weights), sizeof(net->out_weights));
    ifs.read(reinterpret_cast<char*>(net->out_bias), sizeof(net->out_bias));
    if (!ifs) return false;

    g_net = std::move(net);
    g_path = path;
    return true;
}

bool save_network(const std::string& path, const Network& net) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;

    const char magic[8] = {'A','E','G','I','S','C','K','1'};
    uint16_t in_sz = INPUT_SIZE;
    uint16_t hid_sz = HIDDEN_SIZE;
    uint16_t buckets = NUM_BUCKETS;

    ofs.write(magic, 8);
    ofs.write(reinterpret_cast<const char*>(&in_sz), 2);
    ofs.write(reinterpret_cast<const char*>(&hid_sz), 2);
    ofs.write(reinterpret_cast<const char*>(&buckets), 2);
    ofs.write(reinterpret_cast<const char*>(net.ft_weights), sizeof(net.ft_weights));
    ofs.write(reinterpret_cast<const char*>(net.ft_bias), sizeof(net.ft_bias));
    ofs.write(reinterpret_cast<const char*>(net.out_weights), sizeof(net.out_weights));
    ofs.write(reinterpret_cast<const char*>(net.out_bias), sizeof(net.out_bias));
    return ofs.good();
}

void set_enabled(bool enabled) { g_enabled = enabled; }
bool is_enabled() { return g_enabled; }
bool is_loaded() { return g_net != nullptr; }
std::string loaded_path() { return g_path; }

int evaluate(const Board& b) {
    if (!g_net) return 0;

    alignas(64) int16_t acc_b[HIDDEN_SIZE];
    alignas(64) int16_t acc_w[HIDDEN_SIZE];
    std::memcpy(acc_b, g_net->ft_bias, sizeof(acc_b));
    std::memcpy(acc_w, g_net->ft_bias, sizeof(acc_w));

    Bitboard bm = b.men(BLACK);
    Bitboard bk = b.kings_of(BLACK);
    Bitboard wm = b.men(WHITE);
    Bitboard wk = b.kings_of(WHITE);

    while (bm) {
        Square s = pop_lsb(bm);
        add_feature(acc_b, g_net->ft_weights[feature_index(BLACK, BLACK, MAN, s)]);
        add_feature(acc_w, g_net->ft_weights[feature_index(WHITE, BLACK, MAN, s)]);
    }
    while (bk) {
        Square s = pop_lsb(bk);
        add_feature(acc_b, g_net->ft_weights[feature_index(BLACK, BLACK, KING, s)]);
        add_feature(acc_w, g_net->ft_weights[feature_index(WHITE, BLACK, KING, s)]);
    }
    while (wm) {
        Square s = pop_lsb(wm);
        add_feature(acc_b, g_net->ft_weights[feature_index(BLACK, WHITE, MAN, s)]);
        add_feature(acc_w, g_net->ft_weights[feature_index(WHITE, WHITE, MAN, s)]);
    }
    while (wk) {
        Square s = pop_lsb(wk);
        add_feature(acc_b, g_net->ft_weights[feature_index(BLACK, WHITE, KING, s)]);
        add_feature(acc_w, g_net->ft_weights[feature_index(WHITE, WHITE, KING, s)]);
    }

    const int bucket = output_bucket(b.piece_count());
    const int16_t* ow = g_net->out_weights[bucket];

    const int16_t* stm_acc = (b.side_to_move() == BLACK) ? acc_b : acc_w;
    const int16_t* opp_acc = (b.side_to_move() == BLACK) ? acc_w : acc_b;

    int32_t sum = screlu_dot(stm_acc, ow) + screlu_dot(opp_acc, ow + HIDDEN_SIZE);
    int32_t out = (sum / QA + static_cast<int32_t>(g_net->out_bias[bucket])) * SCALE / (QA * QB);

    if (out > SCORE_TB_WIN_IN_MAX - 100) out = SCORE_TB_WIN_IN_MAX - 100;
    if (out < -SCORE_TB_WIN_IN_MAX + 100) out = -SCORE_TB_WIN_IN_MAX + 100;
    return static_cast<int>(out);
}

} // namespace nnue
} // namespace checkers
