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

inline void add_feature(int16_t* acc, const int16_t* w, int hid) {
#if defined(__AVX2__)
    for (int i = 0; i < hid; i += 32) {
        __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
        __m256i b0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i));
        __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 16));
        __m256i b1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 16));
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + i), _mm256_add_epi16(a0, b0));
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + i + 16), _mm256_add_epi16(a1, b1));
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    for (int i = 0; i < hid; i += 16) {
        int16x8_t a0 = vld1q_s16(acc + i);
        int16x8_t b0 = vld1q_s16(w + i);
        int16x8_t a1 = vld1q_s16(acc + i + 8);
        int16x8_t b1 = vld1q_s16(w + i + 8);
        vst1q_s16(acc + i, vaddq_s16(a0, b0));
        vst1q_s16(acc + i + 8, vaddq_s16(a1, b1));
    }
#else
    for (int i = 0; i < hid; ++i) {
        acc[i] = static_cast<int16_t>(acc[i] + w[i]);
    }
#endif
}

inline void sub_feature(int16_t* acc, const int16_t* w, int hid) {
#if defined(__AVX2__)
    for (int i = 0; i < hid; i += 32) {
        __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
        __m256i b0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i));
        __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 16));
        __m256i b1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 16));
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + i), _mm256_sub_epi16(a0, b0));
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + i + 16), _mm256_sub_epi16(a1, b1));
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    for (int i = 0; i < hid; i += 16) {
        int16x8_t a0 = vld1q_s16(acc + i);
        int16x8_t b0 = vld1q_s16(w + i);
        int16x8_t a1 = vld1q_s16(acc + i + 8);
        int16x8_t b1 = vld1q_s16(w + i + 8);
        vst1q_s16(acc + i, vsubq_s16(a0, b0));
        vst1q_s16(acc + i + 8, vsubq_s16(a1, b1));
    }
#else
    for (int i = 0; i < hid; ++i) {
        acc[i] = static_cast<int16_t>(acc[i] - w[i]);
    }
#endif
}

// Single-pass 2x-unrolled fused sub+add: dst[i] = src[i] - w_rem[i] + w_add[i]
inline void sub_add_feature(int16_t* dst, const int16_t* src,
                            const int16_t* w_rem, const int16_t* w_add, int hid) {
#if defined(__AVX2__)
    for (int i = 0; i < hid; i += 32) {
        __m256i s0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
        __m256i r0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w_rem + i));
        __m256i a0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w_add + i));
        __m256i s1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i + 16));
        __m256i r1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w_rem + i + 16));
        __m256i a1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(w_add + i + 16));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_add_epi16(_mm256_sub_epi16(s0, r0), a0));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), _mm256_add_epi16(_mm256_sub_epi16(s1, r1), a1));
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    for (int i = 0; i < hid; i += 16) {
        int16x8_t s0 = vld1q_s16(src + i);
        int16x8_t r0 = vld1q_s16(w_rem + i);
        int16x8_t a0 = vld1q_s16(w_add + i);
        int16x8_t s1 = vld1q_s16(src + i + 8);
        int16x8_t r1 = vld1q_s16(w_rem + i + 8);
        int16x8_t a1 = vld1q_s16(w_add + i + 8);
        vst1q_s16(dst + i, vaddq_s16(vsubq_s16(s0, r0), a0));
        vst1q_s16(dst + i + 8, vaddq_s16(vsubq_s16(s1, r1), a1));
    }
#else
    for (int i = 0; i < hid; ++i) {
        dst[i] = static_cast<int16_t>(src[i] - w_rem[i] + w_add[i]);
    }
#endif
}

inline int32_t screlu_dot(const int16_t* acc, const int16_t* w, int hid) {
#if defined(__AVX2__)
    const __m256i zero = _mm256_setzero_si256();
    const __m256i qa   = _mm256_set1_epi16(static_cast<int16_t>(QA));
    __m256i sum0 = _mm256_setzero_si256();
    __m256i sum1 = _mm256_setzero_si256();
    for (int i = 0; i < hid; i += 32) {
        __m256i v0  = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i)), zero), qa);
        __m256i w0  = _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i));
        __m256i vw0 = _mm256_mullo_epi16(v0, w0);
        sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(v0, vw0));

        __m256i v1  = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 16)), zero), qa);
        __m256i w1  = _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i + 16));
        __m256i vw1 = _mm256_mullo_epi16(v1, w1);
        sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(v1, vw1));
    }
    __m256i sum32 = _mm256_add_epi32(sum0, sum1);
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
    for (int i = 0; i < hid; i += 8) {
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
    for (int i = 0; i < hid; ++i) {
        int32_t v = acc[i];
        if (v < 0) v = 0;
        else if (v > QA) v = QA;
        sum += v * v * static_cast<int32_t>(w[i]);
    }
    return sum;
#endif
}

inline int eval_from_accs(const int16_t* acc_b, const int16_t* acc_w,
                          Color side, int piece_count) {
    const int hid = g_net->hidden_size;
    const int bucket = output_bucket(piece_count);
    const int16_t* ow = g_net->out_weights[bucket];

    const int16_t* stm_acc = (side == BLACK) ? acc_b : acc_w;
    const int16_t* opp_acc = (side == BLACK) ? acc_w : acc_b;

    int32_t sum = screlu_dot(stm_acc, ow, hid) + screlu_dot(opp_acc, ow + hid, hid);
    int32_t out = (sum / QA + static_cast<int32_t>(g_net->out_bias[bucket])) * SCALE / (QA * QB);

    if (out > SCORE_TB_WIN_IN_MAX - 100) out = SCORE_TB_WIN_IN_MAX - 100;
    if (out < -SCORE_TB_WIN_IN_MAX + 100) out = -SCORE_TB_WIN_IN_MAX + 100;
    return static_cast<int>(out);
}

void refresh_full(const Board& b, int16_t* acc_b, int16_t* acc_w) {
    const int hid = g_net->hidden_size;
    std::memcpy(acc_b, g_net->ft_bias, static_cast<size_t>(hid) * sizeof(int16_t));
    std::memcpy(acc_w, g_net->ft_bias, static_cast<size_t>(hid) * sizeof(int16_t));

    Bitboard bm = b.men(BLACK);
    Bitboard bk = b.kings_of(BLACK);
    Bitboard wm = b.men(WHITE);
    Bitboard wk = b.kings_of(WHITE);

    while (bm) {
        Square s = pop_lsb(bm);
        add_feature(acc_b, g_net->ft_weights[feature_index(BLACK, BLACK, MAN, s)], hid);
        add_feature(acc_w, g_net->ft_weights[feature_index(WHITE, BLACK, MAN, s)], hid);
    }
    while (bk) {
        Square s = pop_lsb(bk);
        add_feature(acc_b, g_net->ft_weights[feature_index(BLACK, BLACK, KING, s)], hid);
        add_feature(acc_w, g_net->ft_weights[feature_index(WHITE, BLACK, KING, s)], hid);
    }
    while (wm) {
        Square s = pop_lsb(wm);
        add_feature(acc_b, g_net->ft_weights[feature_index(BLACK, WHITE, MAN, s)], hid);
        add_feature(acc_w, g_net->ft_weights[feature_index(WHITE, WHITE, MAN, s)], hid);
    }
    while (wk) {
        Square s = pop_lsb(wk);
        add_feature(acc_b, g_net->ft_weights[feature_index(BLACK, WHITE, KING, s)], hid);
        add_feature(acc_w, g_net->ft_weights[feature_index(WHITE, WHITE, KING, s)], hid);
    }
}

void apply_delta(const AccEntry& parent, AccEntry& child) {
    const int hid = g_net->hidden_size;
    const AccDelta& d = child.delta;
    if (d.is_null) {
        std::memcpy(child.acc[BLACK], parent.acc[BLACK], static_cast<size_t>(hid) * sizeof(int16_t));
        std::memcpy(child.acc[WHITE], parent.acc[WHITE], static_cast<size_t>(hid) * sizeof(int16_t));
        child.dirty = false;
        return;
    }

    const PieceType pt_from = d.was_king ? KING : MAN;
    const PieceType pt_to   = d.becomes_king ? KING : MAN;
    const Color opp = ~d.mover;

    // Fused single-pass sub+add for both perspectives
    sub_add_feature(child.acc[BLACK], parent.acc[BLACK],
                    g_net->ft_weights[feature_index(BLACK, d.mover, pt_from, d.from)],
                    g_net->ft_weights[feature_index(BLACK, d.mover, pt_to, d.to)], hid);
    sub_add_feature(child.acc[WHITE], parent.acc[WHITE],
                    g_net->ft_weights[feature_index(WHITE, d.mover, pt_from, d.from)],
                    g_net->ft_weights[feature_index(WHITE, d.mover, pt_to, d.to)], hid);

    Bitboard cm = d.cap_men;
    while (cm) {
        Square s = pop_lsb(cm);
        sub_feature(child.acc[BLACK], g_net->ft_weights[feature_index(BLACK, opp, MAN, s)], hid);
        sub_feature(child.acc[WHITE], g_net->ft_weights[feature_index(WHITE, opp, MAN, s)], hid);
    }
    Bitboard ck = d.cap_kings;
    while (ck) {
        Square s = pop_lsb(ck);
        sub_feature(child.acc[BLACK], g_net->ft_weights[feature_index(BLACK, opp, KING, s)], hid);
        sub_feature(child.acc[WHITE], g_net->ft_weights[feature_index(WHITE, opp, KING, s)], hid);
    }
    child.dirty = false;
}

} // namespace

void AccumulatorStack::reset_root(const Board& b) {
    if (!g_net) {
        entries[0].dirty = true;
        return;
    }
    refresh_full(b, entries[0].acc[BLACK], entries[0].acc[WHITE]);
    entries[0].dirty = false;
}

int AccumulatorStack::evaluate(int ply, const Board& b) {
    if (!g_net) return 0;
    if (ply < 0 || ply >= MAX_PLY + 2) {
        return nnue::evaluate(b);
    }

    if (entries[ply].dirty) {
        // Walk back to nearest clean ancestor
        int clean = ply - 1;
        while (clean >= 0 && entries[clean].dirty) --clean;
        if (clean < 0) {
            refresh_full(b, entries[ply].acc[BLACK], entries[ply].acc[WHITE]);
            entries[ply].dirty = false;
        } else {
            for (int p = clean; p < ply; ++p) {
                apply_delta(entries[p], entries[p + 1]);
            }
        }
    }

    return eval_from_accs(entries[ply].acc[BLACK], entries[ply].acc[WHITE],
                          b.side_to_move(), b.piece_count());
}

bool load_network(const std::string& path, bool silent) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;

    char magic[8] = {};
    ifs.read(magic, 8);
    bool is_v1 = (std::memcmp(magic, "AEGISCK1", 8) == 0);
    bool is_v2 = (std::memcmp(magic, "AEGISCK2", 8) == 0);
    if (!ifs || (!is_v1 && !is_v2)) {
        if (!silent) std::cerr << "info string Invalid NNUE header in " << path << "\n";
        return false;
    }

    uint16_t in_sz = 0, hid_sz = 0, buckets = 0;
    ifs.read(reinterpret_cast<char*>(&in_sz), 2);
    ifs.read(reinterpret_cast<char*>(&hid_sz), 2);
    ifs.read(reinterpret_cast<char*>(&buckets), 2);
    if (!ifs || in_sz != INPUT_SIZE || buckets != NUM_BUCKETS ||
        (hid_sz != 128 && hid_sz != 256)) {
        if (!silent) std::cerr << "info string Incompatible NNUE dimensions in " << path << "\n";
        return false;
    }

    auto net = std::make_unique<Network>();
    net->hidden_size = static_cast<int>(hid_sz);

    for (int i = 0; i < INPUT_SIZE; ++i) {
        ifs.read(reinterpret_cast<char*>(net->ft_weights[i]),
                 static_cast<std::streamsize>(hid_sz) * 2);
    }
    ifs.read(reinterpret_cast<char*>(net->ft_bias),
             static_cast<std::streamsize>(hid_sz) * 2);
    for (int b = 0; b < NUM_BUCKETS; ++b) {
        ifs.read(reinterpret_cast<char*>(net->out_weights[b]),
                 static_cast<std::streamsize>(2 * hid_sz) * 2);
    }
    ifs.read(reinterpret_cast<char*>(net->out_bias),
             static_cast<std::streamsize>(NUM_BUCKETS) * 2);
    if (!ifs) return false;

    g_net = std::move(net);
    g_path = path;
    return true;
}

bool save_network(const std::string& path, const Network& net) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;

    const int hid = net.hidden_size;
    const char magic[8] = {'A','E','G','I','S','C','K', (hid == 256 ? '2' : '1')};
    uint16_t in_sz = INPUT_SIZE;
    uint16_t hid_sz = static_cast<uint16_t>(hid);
    uint16_t buckets = NUM_BUCKETS;

    ofs.write(magic, 8);
    ofs.write(reinterpret_cast<const char*>(&in_sz), 2);
    ofs.write(reinterpret_cast<const char*>(&hid_sz), 2);
    ofs.write(reinterpret_cast<const char*>(&buckets), 2);
    for (int i = 0; i < INPUT_SIZE; ++i) {
        ofs.write(reinterpret_cast<const char*>(net.ft_weights[i]),
                  static_cast<std::streamsize>(hid) * 2);
    }
    ofs.write(reinterpret_cast<const char*>(net.ft_bias),
              static_cast<std::streamsize>(hid) * 2);
    for (int b = 0; b < NUM_BUCKETS; ++b) {
        ofs.write(reinterpret_cast<const char*>(net.out_weights[b]),
                  static_cast<std::streamsize>(2 * hid) * 2);
    }
    ofs.write(reinterpret_cast<const char*>(net.out_bias),
              static_cast<std::streamsize>(NUM_BUCKETS) * 2);
    return ofs.good();
}

void set_enabled(bool enabled) { g_enabled = enabled; }
bool is_enabled() { return g_enabled; }
bool is_loaded() { return g_net != nullptr; }
int loaded_hidden_size() { return g_net ? g_net->hidden_size : 0; }
std::string loaded_path() { return g_path; }

int evaluate(const Board& b) {
    if (!g_net) return 0;
    alignas(64) int16_t acc_b[MAX_HIDDEN_SIZE];
    alignas(64) int16_t acc_w[MAX_HIDDEN_SIZE];
    refresh_full(b, acc_b, acc_w);
    return eval_from_accs(acc_b, acc_w, b.side_to_move(), b.piece_count());
}

} // namespace nnue
} // namespace checkers
