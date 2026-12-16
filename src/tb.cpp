#include "tb.hpp"
#include "bitboard.hpp"
#include "movegen.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <fstream>
#include <iostream>
#include <thread>
#include <tuple>
#include <vector>

namespace checkers {
namespace tb {

namespace {

constexpr int MAX_TB_PIECES = 6;
constexpr int MAX_SLICE_DIM = MAX_TB_PIECES + 1;

uint64_t BINOM[33][MAX_TB_PIECES + 1];

struct Slice {
    int bk = 0, bm = 0, wk = 0, wm = 0;
    uint64_t size = 0;
    std::vector<uint8_t> data; // 2 bits per entry (4 entries per byte)
    bool loaded = false;

    inline WDL get(uint64_t idx) const {
        return static_cast<WDL>((data[idx >> 2] >> ((idx & 3u) << 1)) & 3u);
    }
    inline void set(uint64_t idx, WDL v) {
        uint8_t& byte = data[idx >> 2];
        uint8_t shift = static_cast<uint8_t>((idx & 3u) << 1);
        byte = static_cast<uint8_t>((byte & ~(3u << shift)) | ((static_cast<uint8_t>(v) & 3u) << shift));
    }
};

Slice g_slices[MAX_SLICE_DIM][MAX_SLICE_DIM][MAX_SLICE_DIM][MAX_SLICE_DIM];
int g_max_pieces = 0;
bool g_binom_init = false;

void init_binom() {
    if (g_binom_init) return;
    g_binom_init = true;
    for (int n = 0; n <= 32; ++n) {
        BINOM[n][0] = 1;
        for (int k = 1; k <= MAX_TB_PIECES; ++k) {
            if (k > n) BINOM[n][k] = 0;
            else if (k == n) BINOM[n][k] = 1;
            else BINOM[n][k] = BINOM[n - 1][k - 1] + BINOM[n - 1][k];
        }
    }
}

// Combinatorial rank of `k` bits set in `bb` among `n` available bits in `avail`
// (ordered from LSB to MSB).
inline uint64_t rank_subset(Bitboard bb, Bitboard avail, int k) {
    if (k == 0) return 0;
    uint64_t r = 0;
    int pos = 0;
    int seen = 0;
    Bitboard a = avail;
    while (a) {
        Square sq = pop_lsb(a);
        if (bb & sq_bb(sq)) {
            ++seen;
            r += BINOM[pos][seen];
            if (seen == k) break;
        }
        ++pos;
    }
    return r;
}

// Combinatorial unrank: recover `k` bits from `avail` given rank `r`.
inline Bitboard unrank_subset(uint64_t r, Bitboard avail, int k) {
    if (k == 0) return 0;
    int avail_sq[32];
    int n = 0;
    Bitboard a = avail;
    while (a) {
        avail_sq[n++] = pop_lsb(a);
    }

    Bitboard res = 0;
    int rem_k = k;
    for (int pos = n - 1; pos >= 0 && rem_k > 0; --pos) {
        uint64_t c = BINOM[pos][rem_k];
        if (r >= c) {
            r -= c;
            res |= sq_bb(static_cast<Square>(avail_sq[pos]));
            --rem_k;
        }
    }
    return res;
}

inline uint64_t slice_size(int bk, int bm, int wk, int wm) {
    return BINOM[32][bk] *
           BINOM[32 - bk][wk] *
           BINOM[32 - bk - wk][bm] *
           BINOM[32 - bk - wk - bm][wm];
}

inline uint64_t encode_pos(Bitboard bk_bb, Bitboard bm_bb, Bitboard wk_bb, Bitboard wm_bb,
                           int bk, int bm, int wk, int wm) {
    Bitboard avail = BB_ALL;
    uint64_t idx = rank_subset(bk_bb, avail, bk);
    avail ^= bk_bb;

    uint64_t s_wk = BINOM[32 - bk][wk];
    idx = idx * s_wk + rank_subset(wk_bb, avail, wk);
    avail ^= wk_bb;

    uint64_t s_bm = BINOM[32 - bk - wk][bm];
    idx = idx * s_bm + rank_subset(bm_bb, avail, bm);
    avail ^= bm_bb;

    uint64_t s_wm = BINOM[32 - bk - wk - bm][wm];
    idx = idx * s_wm + rank_subset(wm_bb, avail, wm);
    return idx;
}

inline void decode_pos(uint64_t idx, int bk, int bm, int wk, int wm,
                       Bitboard& bk_bb, Bitboard& bm_bb, Bitboard& wk_bb, Bitboard& wm_bb) {
    uint64_t s_wm = BINOM[32 - bk - wk - bm][wm];
    uint64_t r_wm = idx % s_wm; idx /= s_wm;

    uint64_t s_bm = BINOM[32 - bk - wk][bm];
    uint64_t r_bm = idx % s_bm; idx /= s_bm;

    uint64_t s_wk = BINOM[32 - bk][wk];
    uint64_t r_wk = idx % s_wk; idx /= s_wk;

    uint64_t r_bk = idx;

    Bitboard avail = BB_ALL;
    bk_bb = unrank_subset(r_bk, avail, bk);
    avail ^= bk_bb;
    wk_bb = unrank_subset(r_wk, avail, wk);
    avail ^= wk_bb;
    bm_bb = unrank_subset(r_bm, avail, bm);
    avail ^= bm_bb;
    wm_bb = unrank_subset(r_wm, avail, wm);
}

WDL lookup_child_black_to_move(Bitboard bp, Bitboard wp, Bitboard kings) {
    // bp is side to move (Black)
    if (bp == 0) return WDL_LOSS;
    if (wp == 0) return WDL_WIN;
    int bk = popcount(bp & kings);
    int bm = popcount(bp & ~kings);
    int wk = popcount(wp & kings);
    int wm = popcount(wp & ~kings);
    const Slice& sl = g_slices[bk][bm][wk][wm];
    if (!sl.loaded) return WDL_UNKNOWN;
    uint64_t idx = encode_pos(bp & kings, bp & ~kings, wp & kings, wp & ~kings, bk, bm, wk, wm);
    return sl.get(idx);
}

// Evaluate one state (Black to move) in slice `sl` against current TB tables.
// Returns WDL_WIN, WDL_LOSS, or WDL_UNKNOWN (if unresolved).
WDL eval_state(const Slice& sl, uint64_t idx) {
    Bitboard bk_bb, bm_bb, wk_bb, wm_bb;
    decode_pos(idx, sl.bk, sl.bm, sl.wk, sl.wm, bk_bb, bm_bb, wk_bb, wm_bb);

    // Illegal positions (men on promotion rank) are ignored
    if ((bm_bb & BB_RANK_7) || (wm_bb & BB_RANK_0)) {
        return WDL_DRAW;
    }

    Board b;
    b.set_raw(bk_bb | bm_bb, wk_bb | wm_bb, bk_bb | wk_bb, BLACK, 0);

    MoveList list;
    generate_moves(b, list);
    if (list.empty()) {
        return WDL_LOSS;
    }

    bool all_opp_win = true;
    for (int i = 0; i < list.count; ++i) {
        b.make_move(list[i]);
        // After Black moves, White is to move -> flip to canonical Black-to-move
        Bitboard nbp = flip_bb(b.wp());
        Bitboard nwp = flip_bb(b.bp());
        Bitboard nk  = flip_bb(b.kings());
        b.unmake_move();

        WDL child = lookup_child_black_to_move(nbp, nwp, nk);
        if (child == WDL_LOSS) {
            return WDL_WIN;
        }
        if (child != WDL_WIN) {
            all_opp_win = false;
        }
    }

    return all_opp_win ? WDL_LOSS : WDL_UNKNOWN;
}

void solve_slice_pair(Slice& s1, Slice* s2, int threads) {
    s1.size = slice_size(s1.bk, s1.bm, s1.wk, s1.wm);
    s1.data.assign((s1.size + 3) / 4, 0);
    s1.loaded = true;

    if (s2) {
        s2->size = slice_size(s2->bk, s2->bm, s2->wk, s2->wm);
        s2->data.assign((s2->size + 3) / 4, 0);
        s2->loaded = true;
    }

    std::vector<Slice*> pair;
    pair.push_back(&s1);
    if (s2) pair.push_back(s2);

    int num_threads = std::max(1, threads);
    // For tiny slices, single-threaded avoids thread-launch overhead
    if (s1.size < 32768) num_threads = 1;

    // Temporary byte-per-state buffers avoid bit-packing data races across threads
    std::vector<std::vector<uint8_t>> cur_buf(pair.size());
    std::vector<std::vector<uint8_t>> next_buf(pair.size());
    for (size_t p = 0; p < pair.size(); ++p) {
        cur_buf[p].assign(pair[p]->size, WDL_UNKNOWN);
        next_buf[p].assign(pair[p]->size, WDL_UNKNOWN);
    }

    // Iterative retrograde fixed-point
    while (true) {
        std::atomic<uint64_t> changed{0};

        for (size_t p = 0; p < pair.size(); ++p) {
            Slice* sl = pair[p];
            auto& cur = cur_buf[p];
            auto& nxt = next_buf[p];

            auto worker = [&](uint64_t start, uint64_t end) {
                uint64_t local_chg = 0;
                for (uint64_t i = start; i < end; ++i) {
                    if (cur[i] != WDL_UNKNOWN) {
                        nxt[i] = cur[i];
                        continue;
                    }
                    WDL res = eval_state(*sl, i);
                    nxt[i] = static_cast<uint8_t>(res);
                    if (res != WDL_UNKNOWN) {
                        ++local_chg;
                    }
                }
                if (local_chg > 0) changed.fetch_add(local_chg, std::memory_order_relaxed);
            };

            if (num_threads == 1) {
                worker(0, sl->size);
            } else {
                std::vector<std::thread> pool;
                pool.reserve(static_cast<size_t>(num_threads));
                uint64_t chunk = (sl->size + static_cast<uint64_t>(num_threads) - 1) / static_cast<uint64_t>(num_threads);
                for (int t = 0; t < num_threads; ++t) {
                    uint64_t a = static_cast<uint64_t>(t) * chunk;
                    uint64_t b = std::min(sl->size, a + chunk);
                    if (a < b) pool.emplace_back(worker, a, b);
                }
                for (auto& th : pool) th.join();
            }
        }

        // Commit next_buf into both cur_buf and packed slice data
        for (size_t p = 0; p < pair.size(); ++p) {
            Slice* sl = pair[p];
            cur_buf[p].swap(next_buf[p]);
            const auto& cur = cur_buf[p];
            for (uint64_t i = 0; i < sl->size; ++i) {
                if (cur[i] != WDL_UNKNOWN) {
                    sl->set(i, static_cast<WDL>(cur[i]));
                }
            }
        }

        if (changed.load(std::memory_order_relaxed) == 0) {
            break;
        }
    }

    // All remaining UNKNOWN entries are proven DRAW
    for (size_t p = 0; p < pair.size(); ++p) {
        Slice* sl = pair[p];
        const auto& cur = cur_buf[p];
        for (uint64_t i = 0; i < sl->size; ++i) {
            sl->set(i, cur[i] == WDL_UNKNOWN ? WDL_DRAW : static_cast<WDL>(cur[i]));
        }
    }
}

// Simple fast byte-level RLE compression for 2-bit packed WDL arrays:
// Control byte `c`:
//   if (c & 0x80): repeat next byte `(c & 0x7F) + 1` times (1..128)
//   else:          copy next `(c + 1)` literal bytes (1..128)
void rle_compress(const std::vector<uint8_t>& in, std::vector<uint8_t>& out) {
    out.clear();
    const size_t n = in.size();
    size_t i = 0;
    while (i < n) {
        // Count run length
        size_t run = 1;
        while (i + run < n && run < 128 && in[i + run] == in[i]) ++run;
        if (run >= 3) {
            out.push_back(static_cast<uint8_t>(0x80u | (run - 1)));
            out.push_back(in[i]);
            i += run;
        } else {
            size_t lit_start = i;
            size_t lit_len = 0;
            while (i < n && lit_len < 128) {
                size_t r = 1;
                while (i + r < n && r < 3 && in[i + r] == in[i]) ++r;
                if (r >= 3 && lit_len > 0) break;
                ++i;
                ++lit_len;
            }
            out.push_back(static_cast<uint8_t>(lit_len - 1));
            out.insert(out.end(), in.begin() + static_cast<std::ptrdiff_t>(lit_start),
                       in.begin() + static_cast<std::ptrdiff_t>(lit_start + lit_len));
        }
    }
}

bool rle_decompress(const uint8_t* in, size_t in_len, std::vector<uint8_t>& out, size_t expected_len) {
    out.clear();
    out.reserve(expected_len);
    size_t i = 0;
    while (i < in_len) {
        uint8_t c = in[i++];
        if (c & 0x80u) {
            if (i >= in_len) return false;
            size_t cnt = static_cast<size_t>(c & 0x7Fu) + 1;
            uint8_t val = in[i++];
            out.insert(out.end(), cnt, val);
        } else {
            size_t cnt = static_cast<size_t>(c) + 1;
            if (i + cnt > in_len) return false;
            out.insert(out.end(), in + i, in + i + cnt);
            i += cnt;
        }
    }
    return out.size() == expected_len;
}

} // namespace

void init() {
    init_binom();
    if (g_max_pieces >= 2) return;

    // Auto-load prebuilt 4-piece (or larger) tablebase if available on disk
    const char* default_paths[] = {
        "tablebases/aegis-6pc.tb",
        "tablebases/aegis-5pc.tb",
        "tablebases/aegis-4pc.tb",
        "/aegis-4pc.tb"
    };
    for (const char* p : default_paths) {
        if (load(p)) return;
    }

    // Instant zero-file fallback: generate exact 2..3-piece TB in memory (~15 ms)
    generate(3, 1, false);
}

bool generate(int max_p, int threads, bool verbose) {
    init_binom();
    if (max_p < 2 || max_p > MAX_TB_PIECES) return false;

    for (int total = 2; total <= max_p; ++total) {
        for (int total_men = 0; total_men <= total; ++total_men) {
            for (int b_tot = 1; b_tot < total; ++b_tot) {
                int w_tot = total - b_tot;
                for (int bm = 0; bm <= std::min(b_tot, total_men); ++bm) {
                    int wm = total_men - bm;
                    if (wm < 0 || wm > w_tot) continue;
                    int bk = b_tot - bm;
                    int wk = w_tot - wm;

                    if (g_slices[bk][bm][wk][wm].loaded) continue;

                    Slice& s1 = g_slices[bk][bm][wk][wm];
                    s1.bk = bk; s1.bm = bm; s1.wk = wk; s1.wm = wm;

                    Slice* s2 = nullptr;
                    if (bk != wk || bm != wm) {
                        s2 = &g_slices[wk][wm][bk][bm];
                        s2->bk = wk; s2->bm = wm; s2->wk = bk; s2->wm = bm;
                    }

                    solve_slice_pair(s1, s2, threads);

                    if (verbose) {
                        std::cout << "[TB] Solved " << bk << "K" << bm << "M vs "
                                  << wk << "K" << wm << "M (" << s1.size << " states"
                                  << (s2 ? " x2" : "") << ")\n" << std::flush;
                    }
                }
            }
        }
    }

    g_max_pieces = std::max(g_max_pieces, max_p);
    return true;
}

bool save(const std::string& path) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;

    const char magic[8] = {'A','E','G','I','S','T','B','1'};
    ofs.write(magic, 8);

    uint8_t mp = static_cast<uint8_t>(g_max_pieces);
    ofs.write(reinterpret_cast<const char*>(&mp), 1);

    std::vector<const Slice*> loaded_slices;
    for (int bk = 0; bk <= MAX_TB_PIECES; ++bk)
        for (int bm = 0; bm <= MAX_TB_PIECES; ++bm)
            for (int wk = 0; wk <= MAX_TB_PIECES; ++wk)
                for (int wm = 0; wm <= MAX_TB_PIECES; ++wm)
                    if (g_slices[bk][bm][wk][wm].loaded)
                        loaded_slices.push_back(&g_slices[bk][bm][wk][wm]);

    uint32_t count = static_cast<uint32_t>(loaded_slices.size());
    ofs.write(reinterpret_cast<const char*>(&count), 4);

    std::vector<uint8_t> comp;
    for (const Slice* sl : loaded_slices) {
        rle_compress(sl->data, comp);
        uint8_t dims[4] = {
            static_cast<uint8_t>(sl->bk),
            static_cast<uint8_t>(sl->bm),
            static_cast<uint8_t>(sl->wk),
            static_cast<uint8_t>(sl->wm)
        };
        uint64_t sz = sl->size;
        uint32_t comp_len = static_cast<uint32_t>(comp.size());
        ofs.write(reinterpret_cast<const char*>(dims), 4);
        ofs.write(reinterpret_cast<const char*>(&sz), 8);
        ofs.write(reinterpret_cast<const char*>(&comp_len), 4);
        ofs.write(reinterpret_cast<const char*>(comp.data()), static_cast<std::streamsize>(comp_len));
    }

    return ofs.good();
}

bool load(const std::string& path) {
    init_binom();
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;

    char magic[8] = {};
    ifs.read(magic, 8);
    if (!ifs || std::memcmp(magic, "AEGISTB1", 8) != 0) return false;

    uint8_t mp = 0;
    uint32_t count = 0;
    ifs.read(reinterpret_cast<char*>(&mp), 1);
    ifs.read(reinterpret_cast<char*>(&count), 4);
    if (!ifs || mp < 2 || mp > MAX_TB_PIECES) return false;

    std::vector<uint8_t> comp;
    for (uint32_t i = 0; i < count; ++i) {
        uint8_t dims[4] = {};
        uint64_t sz = 0;
        uint32_t comp_len = 0;
        ifs.read(reinterpret_cast<char*>(dims), 4);
        ifs.read(reinterpret_cast<char*>(&sz), 8);
        ifs.read(reinterpret_cast<char*>(&comp_len), 4);
        if (!ifs) return false;

        int bk = dims[0], bm = dims[1], wk = dims[2], wm = dims[3];
        if (bk + bm + wk + wm > MAX_TB_PIECES) return false;

        comp.resize(comp_len);
        ifs.read(reinterpret_cast<char*>(comp.data()), static_cast<std::streamsize>(comp_len));
        if (!ifs) return false;

        Slice& sl = g_slices[bk][bm][wk][wm];
        sl.bk = bk; sl.bm = bm; sl.wk = wk; sl.wm = wm;
        sl.size = sz;
        size_t expected_bytes = static_cast<size_t>((sz + 3) / 4);
        if (!rle_decompress(comp.data(), comp.size(), sl.data, expected_bytes)) {
            return false;
        }
        sl.loaded = true;
    }

    g_max_pieces = std::max(g_max_pieces, static_cast<int>(mp));
    return true;
}

int max_pieces() {
    return g_max_pieces;
}

WDL probe_raw(Bitboard bp, Bitboard wp, Bitboard kings) {
    if (bp == 0) return WDL_LOSS;
    if (wp == 0) return WDL_WIN;
    int total = popcount(bp | wp);
    if (total > g_max_pieces) return WDL_UNKNOWN;
    return lookup_child_black_to_move(bp, wp, kings);
}

WDL probe(const Board& b) {
    if (b.piece_count() > g_max_pieces) return WDL_UNKNOWN;
    if (b.side_to_move() == BLACK) {
        return probe_raw(b.bp(), b.wp(), b.kings());
    } else {
        return probe_raw(flip_bb(b.wp()), flip_bb(b.bp()), flip_bb(b.kings()));
    }
}

SliceStats stats() {
    SliceStats st;
    st.max_pieces = g_max_pieces;
    for (int bk = 0; bk <= MAX_TB_PIECES; ++bk) {
        for (int bm = 0; bm <= MAX_TB_PIECES; ++bm) {
            for (int wk = 0; wk <= MAX_TB_PIECES; ++wk) {
                for (int wm = 0; wm <= MAX_TB_PIECES; ++wm) {
                    const Slice& sl = g_slices[bk][bm][wk][wm];
                    if (!sl.loaded) continue;
                    ++st.total_slices;
                    st.total_positions += sl.size;
                    for (uint64_t i = 0; i < sl.size; ++i) {
                        WDL w = sl.get(i);
                        if (w == WDL_WIN) ++st.wins;
                        else if (w == WDL_DRAW) ++st.draws;
                        else if (w == WDL_LOSS) ++st.losses;
                    }
                }
            }
        }
    }
    return st;
}

} // namespace tb
} // namespace checkers
