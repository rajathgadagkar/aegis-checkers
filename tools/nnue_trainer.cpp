#include "bitboard.hpp"
#include "board.hpp"
#include "book.hpp"
#include "eval.hpp"
#include "movegen.hpp"
#include "nnue.hpp"
#include "search.hpp"
#include "tb.hpp"
#include "zobrist.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <iostream>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace checkers;

struct Sample {
    Bitboard bp, wp, kings;
    Color side;
    int16_t score; // from side-to-move perspective
    int8_t result; // +1 win, 0 draw, -1 loss from side-to-move perspective
};

static inline double sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

int main(int argc, char** argv) {
    bb::init();
    zobrist::init();
    book::init();
    tb::init();

    int num_games = 600;
    int search_depth = 6;
    int epochs = 25;
    int threads = static_cast<int>(std::thread::hardware_concurrency());
    if (threads < 1) threads = 1;
    double lr = 0.004;
    double wdl_blend = 0.20;
    std::string out_path = "networks/aegis-ck-v1.nnue";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--games" && i + 1 < argc) num_games = std::stoi(argv[++i]);
        else if (a == "--depth" && i + 1 < argc) search_depth = std::stoi(argv[++i]);
        else if (a == "--epochs" && i + 1 < argc) epochs = std::stoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--lr" && i + 1 < argc) lr = std::stod(argv[++i]);
        else if (a == "--wdl" && i + 1 < argc) wdl_blend = std::stod(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    book::set_enabled(false);
    nnue::set_enabled(false);

    std::cout << "AegisCheckers NNUE Trainer (AEGISCK1: (128->128)x2->8 SCReLU)\n";
    std::cout << "Generating " << num_games << " self-play games @ depth " << search_depth
              << " on " << threads << " threads...\n" << std::flush;

    std::vector<Sample> dataset;
    std::mutex ds_mtx;
    std::atomic<int> games_done{0};

    auto gen_worker = [&](int tid) {
        Searcher searcher(4, 1);
        std::mt19937_64 rng(0xAE615000ULL + static_cast<uint64_t>(tid) * 1337ULL);
        std::vector<Sample> local_all;

        while (true) {
            int g = games_done.fetch_add(1);
            if (g >= num_games) break;

            Board b;
            b.set_startpos();
            searcher.clear_tt();

            // Random opening diversification (4..6 plies)
            int rand_plies = 4 + static_cast<int>(rng() % 3);
            for (int p = 0; p < rand_plies; ++p) {
                MoveList ml;
                generate_moves(b, ml);
                if (ml.empty()) break;
                b.make_move(ml[static_cast<int>(rng() % static_cast<uint64_t>(ml.count))]);
            }

            std::vector<Sample> game_samples;
            int game_res_black = 0; // +1 black win, -1 white win, 0 draw

            for (int ply = 0; ply < 180; ++ply) {
                MoveList ml;
                generate_moves(b, ml);
                if (ml.empty()) {
                    game_res_black = (b.side_to_move() == BLACK) ? -1 : 1;
                    break;
                }
                if (b.is_draw(true, 0)) {
                    game_res_black = 0;
                    break;
                }
                if (b.piece_count() <= tb::max_pieces()) {
                    tb::WDL w = tb::probe(b);
                    if (w == tb::WDL_WIN) {
                        game_res_black = (b.side_to_move() == BLACK) ? 1 : -1;
                        break;
                    } else if (w == tb::WDL_LOSS) {
                        game_res_black = (b.side_to_move() == BLACK) ? -1 : 1;
                        break;
                    } else if (w == tb::WDL_DRAW) {
                        game_res_black = 0;
                        break;
                    }
                }

                SearchLimits lim;
                lim.max_depth = search_depth;
                lim.silent = true;
                SearchResult r = searcher.search(b, lim);
                if (r.best_move.is_null()) break;

                // Adjudicate decisive positions
                if (std::abs(r.score) > 1200) {
                    int side_win = (r.score > 0) ? 1 : -1;
                    game_res_black = (b.side_to_move() == BLACK) ? side_win : -side_win;
                    break;
                }

                // Record quiet positions only (no forced capture pending)
                if (!has_captures(b) && std::abs(r.score) < 2000) {
                    Sample s;
                    s.bp = b.bp();
                    s.wp = b.wp();
                    s.kings = b.kings();
                    s.side = b.side_to_move();
                    s.score = static_cast<int16_t>(r.score);
                    s.result = 0;
                    game_samples.push_back(s);
                }

                b.make_move(r.best_move);
            }

            for (auto& s : game_samples) {
                s.result = static_cast<int8_t>(s.side == BLACK ? game_res_black : -game_res_black);
                local_all.push_back(s);
            }
        }

        std::lock_guard<std::mutex> lk(ds_mtx);
        dataset.insert(dataset.end(), local_all.begin(), local_all.end());
    };

    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) pool.emplace_back(gen_worker, t);
    for (auto& th : pool) th.join();
    auto gen_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();

    std::cout << "Collected " << dataset.size() << " quiet labeled positions in " << gen_ms << " ms.\n" << std::flush;
    if (dataset.empty()) {
        std::cerr << "Error: no training positions collected.\n";
        return 1;
    }

    // Float weights for Adam optimization
    constexpr int IN = nnue::INPUT_SIZE;
    constexpr int HID = nnue::HIDDEN_SIZE;
    constexpr int BKT = nnue::NUM_BUCKETS;

    std::vector<float> ft_w(IN * HID, 0.0f), ft_m(IN * HID, 0.0f), ft_v(IN * HID, 0.0f);
    std::vector<float> ft_b(HID, 0.0f),      ft_bm(HID, 0.0f),     ft_bv(HID, 0.0f);
    std::vector<float> out_w(BKT * 2 * HID, 0.0f), out_m(BKT * 2 * HID, 0.0f), out_v(BKT * 2 * HID, 0.0f);
    std::vector<float> out_b(BKT, 0.0f),           out_bm(BKT, 0.0f),          out_bv(BKT, 0.0f);

    std::mt19937 rng(42);
    std::normal_distribution<float> dist_ft(0.0f, 0.08f);
    std::normal_distribution<float> dist_out(0.0f, 0.05f);
    for (auto& x : ft_w) x = dist_ft(rng);
    for (auto& x : out_w) x = dist_out(rng);

    const double k_scale = 1.0 / 250.0; // logistic scaling for checkers centipawns
    const int batch_size = 256;
    const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
    int step = 0;

    std::vector<size_t> order(dataset.size());
    for (size_t i = 0; i < dataset.size(); ++i) order[i] = i;

    std::vector<float> g_ft_w(IN * HID), g_ft_b(HID), g_out_w(BKT * 2 * HID), g_out_b(BKT);

    for (int ep = 1; ep <= epochs; ++ep) {
        std::shuffle(order.begin(), order.end(), rng);
        double epoch_loss = 0.0;
        double cur_lr = lr * std::pow(0.95, ep - 1);

        for (size_t start = 0; start < order.size(); start += batch_size) {
            size_t end = std::min(order.size(), start + batch_size);
            float inv_bs = 1.0f / static_cast<float>(end - start);

            std::fill(g_ft_w.begin(), g_ft_w.end(), 0.0f);
            std::fill(g_ft_b.begin(), g_ft_b.end(), 0.0f);
            std::fill(g_out_w.begin(), g_out_w.end(), 0.0f);
            std::fill(g_out_b.begin(), g_out_b.end(), 0.0f);

            for (size_t idx = start; idx < end; ++idx) {
                const Sample& s = dataset[order[idx]];
                int f_stm[24], f_opp[24];
                int n_stm = 0, n_opp = 0;

                auto extract = [&](Bitboard bb, Color pc, PieceType pt) {
                    while (bb) {
                        Square sq = pop_lsb(bb);
                        f_stm[n_stm++] = nnue::feature_index(s.side, pc, pt, sq);
                        f_opp[n_opp++] = nnue::feature_index(~s.side, pc, pt, sq);
                    }
                };
                extract(s.bp & ~s.kings, BLACK, MAN);
                extract(s.bp &  s.kings, BLACK, KING);
                extract(s.wp & ~s.kings, WHITE, MAN);
                extract(s.wp &  s.kings, WHITE, KING);

                int bkt = nnue::output_bucket(popcount(s.bp | s.wp));

                float acc_s[HID], acc_o[HID];
                for (int h = 0; h < HID; ++h) {
                    acc_s[h] = ft_b[h];
                    acc_o[h] = ft_b[h];
                }
                for (int i = 0; i < n_stm; ++i) {
                    const float* w = &ft_w[f_stm[i] * HID];
                    for (int h = 0; h < HID; ++h) acc_s[h] += w[h];
                }
                for (int i = 0; i < n_opp; ++i) {
                    const float* w = &ft_w[f_opp[i] * HID];
                    for (int h = 0; h < HID; ++h) acc_o[h] += w[h];
                }

                // SCReLU forward
                const float* ow = &out_w[bkt * 2 * HID];
                float pred = out_b[bkt];
                float act_s[HID], act_o[HID];
                for (int h = 0; h < HID; ++h) {
                    float cs = std::clamp(acc_s[h], 0.0f, 1.0f);
                    float co = std::clamp(acc_o[h], 0.0f, 1.0f);
                    act_s[h] = cs * cs;
                    act_o[h] = co * co;
                    pred += act_s[h] * ow[h] + act_o[h] * ow[HID + h];
                }

                double p = sigmoid(static_cast<double>(pred) * static_cast<double>(nnue::SCALE) * k_scale);
                double t_eval = sigmoid(static_cast<double>(s.score) * k_scale);
                double t_wdl  = 0.5 * (static_cast<double>(s.result) + 1.0);
                double target = (1.0 - wdl_blend) * t_eval + wdl_blend * t_wdl;

                double diff = p - target;
                epoch_loss += diff * diff;

                float d_pred = static_cast<float>(2.0 * diff * p * (1.0 - p) * static_cast<double>(nnue::SCALE) * k_scale) * inv_bs;
                g_out_b[bkt] += d_pred;

                float* g_ow = &g_out_w[bkt * 2 * HID];
                float d_acc_s[HID], d_acc_o[HID];
                for (int h = 0; h < HID; ++h) {
                    g_ow[h]       += d_pred * act_s[h];
                    g_ow[HID + h] += d_pred * act_o[h];

                    float cs = std::clamp(acc_s[h], 0.0f, 1.0f);
                    float co = std::clamp(acc_o[h], 0.0f, 1.0f);
                    d_acc_s[h] = (acc_s[h] > 0.0f && acc_s[h] < 1.0f) ? (d_pred * ow[h] * 2.0f * cs) : 0.0f;
                    d_acc_o[h] = (acc_o[h] > 0.0f && acc_o[h] < 1.0f) ? (d_pred * ow[HID + h] * 2.0f * co) : 0.0f;
                    g_ft_b[h] += d_acc_s[h] + d_acc_o[h];
                }

                for (int i = 0; i < n_stm; ++i) {
                    float* gw = &g_ft_w[f_stm[i] * HID];
                    for (int h = 0; h < HID; ++h) gw[h] += d_acc_s[h];
                }
                for (int i = 0; i < n_opp; ++i) {
                    float* gw = &g_ft_w[f_opp[i] * HID];
                    for (int h = 0; h < HID; ++h) gw[h] += d_acc_o[h];
                }
            }

            // Adam step
            ++step;
            float bc1 = 1.0f - std::pow(beta1, static_cast<float>(step));
            float bc2 = 1.0f - std::pow(beta2, static_cast<float>(step));
            float step_lr = static_cast<float>(cur_lr) * std::sqrt(bc2) / bc1;

            auto adam_upd = [&](std::vector<float>& w, std::vector<float>& m, std::vector<float>& v,
                                const std::vector<float>& g, float clip) {
                for (size_t i = 0; i < w.size(); ++i) {
                    m[i] = beta1 * m[i] + (1.0f - beta1) * g[i];
                    v[i] = beta2 * v[i] + (1.0f - beta2) * g[i] * g[i];
                    w[i] -= step_lr * m[i] / (std::sqrt(v[i]) + eps);
                    w[i] = std::clamp(w[i], -clip, clip);
                }
            };

            adam_upd(ft_w,  ft_m,  ft_v,  g_ft_w,  1.98f);
            adam_upd(ft_b,  ft_bm, ft_bv, g_ft_b,  1.98f);
            adam_upd(out_w, out_m, out_v, g_out_w, 1.98f); // keeps |quant_w| <= 127 for exact int16 AVX2/NEON
            adam_upd(out_b, out_bm, out_bv, g_out_b, 8.0f);
        }

        double mse = epoch_loss / static_cast<double>(dataset.size());
        if (ep == 1 || ep % 5 == 0 || ep == epochs) {
            std::cout << "Epoch " << ep << "/" << epochs << " | MSE: " << mse << "\n" << std::flush;
        }
    }

    // Quantize to AEGISCK1 int16 network
    nnue::Network qnet{};
    for (int i = 0; i < IN; ++i) {
        for (int h = 0; h < HID; ++h) {
            qnet.ft_weights[i][h] = static_cast<int16_t>(
                std::clamp<int>(static_cast<int>(std::lround(ft_w[i * HID + h] * nnue::QA)), -32000, 32000));
        }
    }
    for (int h = 0; h < HID; ++h) {
        qnet.ft_bias[h] = static_cast<int16_t>(
            std::clamp<int>(static_cast<int>(std::lround(ft_b[h] * nnue::QA)), -32000, 32000));
    }
    for (int b = 0; b < BKT; ++b) {
        for (int h = 0; h < 2 * HID; ++h) {
            qnet.out_weights[b][h] = static_cast<int16_t>(
                std::clamp<int>(static_cast<int>(std::lround(out_w[b * 2 * HID + h] * nnue::QB)), -127, 127));
        }
        qnet.out_bias[b] = static_cast<int16_t>(
            std::clamp<int>(static_cast<int>(std::lround(out_b[b] * nnue::QA * nnue::QB)), -32000, 32000));
    }

    if (!nnue::save_network(out_path, qnet)) {
        std::cerr << "Error: failed to save NNUE network to " << out_path << "\n";
        return 1;
    }
    std::cout << "Saved quantized AEGISCK1 network to " << out_path << "\n";
    return 0;
}
