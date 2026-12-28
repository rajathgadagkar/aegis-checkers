#include "bitboard.hpp"
#include "board.hpp"
#include "book.hpp"
#include "eval.hpp"
#include "movegen.hpp"
#include "nnue.hpp"
#include "search.hpp"
#include "tb.hpp"
#include "training_rng.hpp"
#include "zobrist.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include <utility>

using namespace checkers;

struct Sample {
    Bitboard bp, wp, kings;
    Color side;
    int16_t score;
    int8_t result;
    uint32_t game_id;
};

static inline double sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

int main(int argc, char** argv) {
    bb::init();
    zobrist::init();
    book::init();
    tb::init();

    int num_games = 2000;
    int search_depth = 8;
    int epochs = 30;
    int hidden_size = 256;
    int threads = static_cast<int>(std::thread::hardware_concurrency());
    if (threads < 1) threads = 1;
    double lr = 0.003;
    double wdl_blend = 0.25;
    std::string selfplay_net;
    std::string out_path = "networks/aegis-ck-v2.nnue";
    uint64_t seed = 0;                 // pass a different --seed for each accumulated self-play batch
    std::string save_data;             // append generated samples (binary) to this file
    std::vector<std::string> load_data; // extra sample files to train on
    std::string init_net;              // warm-start weights from an existing .nnue
    bool allow_empty_validation = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--games" && i + 1 < argc) num_games = std::stoi(argv[++i]);
        else if (a == "--depth" && i + 1 < argc) search_depth = std::stoi(argv[++i]);
        else if (a == "--epochs" && i + 1 < argc) epochs = std::stoi(argv[++i]);
        else if (a == "--hidden" && i + 1 < argc) hidden_size = std::stoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--lr" && i + 1 < argc) lr = std::stod(argv[++i]);
        else if (a == "--wdl" && i + 1 < argc) wdl_blend = std::stod(argv[++i]);
        else if (a == "--selfplay-net" && i + 1 < argc) selfplay_net = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (a == "--save-data" && i + 1 < argc) save_data = argv[++i];
        else if (a == "--load-data" && i + 1 < argc) load_data.push_back(argv[++i]);
        else if (a == "--init" && i + 1 < argc) init_net = argv[++i];
        else if (a == "--allow-empty-validation") allow_empty_validation = true;
    }

    if (num_games < 0 || search_depth < 1 || epochs < 1 || threads < 1) {
        std::cerr << "Error: games must be non-negative; depth, epochs and threads must be positive.\n";
        return 1;
    }
    if (!std::isfinite(lr) || lr <= 0.0 ||
        !std::isfinite(wdl_blend) || wdl_blend < 0.0 || wdl_blend > 1.0) {
        std::cerr << "Error: learning rate must be finite and positive, and --wdl must be in [0, 1].\n";
        return 1;
    }
    const bool output_is_loaded_dataset =
        std::find(load_data.begin(), load_data.end(), out_path) != load_data.end();
    if (out_path.empty() || (!selfplay_net.empty() && out_path == selfplay_net) ||
        (!init_net.empty() && out_path == init_net) ||
        (!save_data.empty() && out_path == save_data) || output_is_loaded_dataset ||
        (!save_data.empty() && (save_data == selfplay_net || save_data == init_net))) {
        std::cerr << "Error: output/sample paths must not overwrite the teacher, warm-start network, or an input dataset.\n";
        return 1;
    }

    if (hidden_size != 128 && hidden_size != 256) hidden_size = 256;

    book::set_enabled(false);
    if (!selfplay_net.empty()) {
        if (!nnue::load_network(selfplay_net, false)) {
            std::cerr << "Error: --selfplay-net was supplied but could not be loaded: "
                      << selfplay_net << "\n";
            return 1;
        }
        nnue::set_enabled(true);
        std::cout << "Bootstrapping self-play with teacher network: " << selfplay_net << "\n";
    } else {
        nnue::set_enabled(false);
        std::cout << "Bootstrapping self-play with tapered HCE\n";
    }

    std::cout << "AegisCheckers NNUE Trainer (AEGISCK" << (hidden_size == 256 ? "2" : "1")
              << ": (128->" << hidden_size << ")x2->8 SCReLU + SWA)\n";
    std::cout << "Generating " << num_games << " self-play games @ depth " << search_depth
              << " on " << threads << " threads (TB up to " << tb::max_pieces() << "-piece)...\n"
              << std::flush;

    std::vector<std::vector<Sample>> samples_by_game(static_cast<size_t>(num_games));
    std::atomic<int> games_done{0};

    auto gen_worker = [&]() {
        Searcher searcher(4, 1);

        while (true) {
            int g = games_done.fetch_add(1);
            if (g >= num_games) break;

            Board b;
            b.set_startpos();
            searcher.reset_for_new_game();
            std::mt19937_64 rng(training_rng::game_seed(seed, static_cast<uint64_t>(g)));

            // 4..7 random opening plies for broad coverage
            int rand_plies = 4 + static_cast<int>(rng() % 4);
            for (int p = 0; p < rand_plies; ++p) {
                MoveList ml;
                generate_moves(b, ml);
                if (ml.empty()) break;
                b.make_move(ml[static_cast<int>(rng() % static_cast<uint64_t>(ml.count))]);
            }

            std::vector<Sample> game_samples;
            int game_res_black = 0;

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

                if (std::abs(r.score) > 1200) {
                    int side_win = (r.score > 0) ? 1 : -1;
                    game_res_black = (b.side_to_move() == BLACK) ? side_win : -side_win;
                    break;
                }

                if (!has_captures(b) && std::abs(r.score) < 2000) {
                    Sample s{};
                    s.bp = b.bp();
                    s.wp = b.wp();
                    s.kings = b.kings();
                    s.side = b.side_to_move();
                    s.score = static_cast<int16_t>(r.score);
                    s.result = 0;
                    s.game_id = static_cast<uint32_t>(g);
                    game_samples.push_back(s);
                }

                b.make_move(r.best_move);
            }

            for (auto& s : game_samples) {
                s.result = static_cast<int8_t>(s.side == BLACK ? game_res_black : -game_res_black);
            }
            samples_by_game[static_cast<size_t>(g)] = std::move(game_samples);
        }
    };

    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) pool.emplace_back(gen_worker);
    for (auto& th : pool) th.join();
    auto gen_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();

    std::vector<Sample> train_ds;
    std::vector<Sample> val_ds;
    for (int g = 0; g < num_games; ++g) {
        const bool is_val = (g % 20 == 0); // stable, leak-free game-level split
        auto& dst = is_val ? val_ds : train_ds;
        const auto& game_samples = samples_by_game[static_cast<size_t>(g)];
        dst.insert(dst.end(), game_samples.begin(), game_samples.end());
    }

    std::cout << "Self-play master seed: " << seed << "\n"
              << "Collected " << train_ds.size() << " train + " << val_ds.size()
              << " val quiet positions in " << gen_ms << " ms.\n" << std::flush;

    auto sample_is_valid = [](const Sample& smp) {
        const Bitboard occupancy = smp.bp | smp.wp;
        return (smp.bp & smp.wp) == 0 &&
               (smp.kings & ~occupancy) == 0 &&
               popcount(occupancy) <= 24 &&
               (smp.side == BLACK || smp.side == WHITE) &&
               smp.score > -2000 && smp.score < 2000 &&
               smp.result >= -1 && smp.result <= 1;
    };

    // Persist freshly generated samples (append) so datasets can be built across runs.
    if (!save_data.empty() && (!train_ds.empty() || !val_ds.empty())) {
        std::ofstream ofs(save_data, std::ios::binary | std::ios::app);
        if (!ofs) {
            std::cerr << "Error: cannot open sample output file: " << save_data << "\n";
            return 1;
        }
        for (int pass = 0; pass < 2; ++pass) {
            const auto& ds = pass ? val_ds : train_ds;
            const uint8_t flag = static_cast<uint8_t>(pass);
            for (const auto& smp : ds) {
                if (!sample_is_valid(smp)) {
                    std::cerr << "Error: generated an invalid training sample.\n";
                    return 1;
                }
                ofs.write(reinterpret_cast<const char*>(&smp), sizeof(Sample));
                ofs.write(reinterpret_cast<const char*>(&flag), 1);
                if (!ofs) {
                    std::cerr << "Error: failed while writing sample output file: "
                              << save_data << "\n";
                    return 1;
                }
            }
        }
        std::cout << "Appended samples to " << save_data << "\n";
    }

    for (const auto& path : load_data) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) {
            std::cerr << "Error: cannot open sample input file: " << path << "\n";
            return 1;
        }

        size_t nt = 0, nv = 0;
        while (true) {
            Sample smp{};
            ifs.read(reinterpret_cast<char*>(&smp), sizeof(Sample));
            if (ifs.gcount() == 0 && ifs.eof()) break;
            if (!ifs || ifs.gcount() != static_cast<std::streamsize>(sizeof(Sample))) {
                std::cerr << "Error: truncated sample record in " << path << "\n";
                return 1;
            }

            uint8_t flag = 0;
            if (!ifs.read(reinterpret_cast<char*>(&flag), 1) || flag > 1) {
                std::cerr << "Error: missing or invalid split flag in " << path << "\n";
                return 1;
            }
            if (!sample_is_valid(smp)) {
                std::cerr << "Error: invalid position or label in sample file: "
                          << path << "\n";
                return 1;
            }

            if (flag) {
                val_ds.push_back(smp);
                ++nv;
            } else {
                train_ds.push_back(smp);
                ++nt;
            }
        }
        std::cout << "Loaded " << nt << " train + " << nv << " val samples from "
                  << path << "\n";
    }

    std::cout << "Dataset: " << train_ds.size() << " train / " << val_ds.size()
              << " val\n" << std::flush;
    if (train_ds.empty()) {
        std::cerr << "Error: no training samples were loaded or generated.\n";
        return 1;
    }
    if (val_ds.empty() && !allow_empty_validation) {
        std::cerr << "Error: validation split is empty. Generate/load held-out games, "
                     "or pass --allow-empty-validation to opt out explicitly.\n";
        return 1;
    }

    constexpr int IN = nnue::INPUT_SIZE;
    const int HID = hidden_size;
    constexpr int BKT = nnue::NUM_BUCKETS;

    std::vector<float> ft_w(IN * HID, 0.0f), ft_m(IN * HID, 0.0f), ft_v(IN * HID, 0.0f);
    std::vector<float> ft_b(HID, 0.0f),      ft_bm(HID, 0.0f),     ft_bv(HID, 0.0f);
    std::vector<float> out_w(BKT * 2 * HID, 0.0f), out_m(BKT * 2 * HID, 0.0f), out_v(BKT * 2 * HID, 0.0f);
    std::vector<float> out_b(BKT, 0.0f),           out_bm(BKT, 0.0f),          out_bv(BKT, 0.0f);

    // SWA accumulators (last 5 epochs)
    std::vector<float> swa_ft_w(IN * HID, 0.0f), swa_ft_b(HID, 0.0f);
    std::vector<float> swa_out_w(BKT * 2 * HID, 0.0f), swa_out_b(BKT, 0.0f);
    int swa_count = 0;

    std::mt19937 rng(static_cast<std::mt19937::result_type>(
        training_rng::game_seed(seed, UINT64_MAX)));
    std::normal_distribution<float> dist_ft(0.0f, 0.06f);
    std::normal_distribution<float> dist_out(0.0f, 0.04f);
    for (auto& x : ft_w) x = dist_ft(rng);
    for (auto& x : out_w) x = dist_out(rng);


    const double k_scale = 1.0 / 250.0;
    const int batch_size = 256;
    const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
    int step = 0;

    std::vector<size_t> order(train_ds.size());
    for (size_t i = 0; i < train_ds.size(); ++i) order[i] = i;

    std::vector<float> g_ft_w(IN * HID), g_ft_b(HID), g_out_w(BKT * 2 * HID), g_out_b(BKT);

    auto eval_mse = [&](const std::vector<Sample>& ds,
                        const std::vector<float>& fw, const std::vector<float>& fb,
                        const std::vector<float>& ow_all, const std::vector<float>& ob_all) {
        if (ds.empty()) return 0.0;
        double loss = 0.0;
        std::vector<float> acc_s(HID), acc_o(HID);
        for (const auto& s : ds) {
            std::copy(fb.begin(), fb.end(), acc_s.begin());
            std::copy(fb.begin(), fb.end(), acc_o.begin());
            auto add_bb = [&](Bitboard bb, Color pc, PieceType pt) {
                while (bb) {
                    Square sq = pop_lsb(bb);
                    const float* ws = &fw[nnue::feature_index(s.side, pc, pt, sq) * HID];
                    const float* wo = &fw[nnue::feature_index(~s.side, pc, pt, sq) * HID];
                    for (int h = 0; h < HID; ++h) { acc_s[h] += ws[h]; acc_o[h] += wo[h]; }
                }
            };
            add_bb(s.bp & ~s.kings, BLACK, MAN);
            add_bb(s.bp &  s.kings, BLACK, KING);
            add_bb(s.wp & ~s.kings, WHITE, MAN);
            add_bb(s.wp &  s.kings, WHITE, KING);

            int bkt = nnue::output_bucket(popcount(s.bp | s.wp));
            const float* ow = &ow_all[bkt * 2 * HID];
            float pred = ob_all[bkt];
            for (int h = 0; h < HID; ++h) {
                float cs = std::clamp(acc_s[h], 0.0f, 1.0f);
                float co = std::clamp(acc_o[h], 0.0f, 1.0f);
                pred += cs * cs * ow[h] + co * co * ow[HID + h];
            }
            double p = sigmoid(static_cast<double>(pred) * static_cast<double>(nnue::SCALE) * k_scale);
            double t = (1.0 - wdl_blend) * sigmoid(static_cast<double>(s.score) * k_scale) +
                       wdl_blend * 0.5 * (static_cast<double>(s.result) + 1.0);
            double d = p - t;
            loss += d * d;
        }
        return loss / static_cast<double>(ds.size());
    };

    // Warm start: dequantize an existing network so training refines rather than restarts
    if (!init_net.empty()) {
        if (!nnue::load_network(init_net, true) || !nnue::loaded_network() ||
            nnue::loaded_network()->hidden_size != HID) {
            std::cerr << "Error: --init network missing or hidden size mismatch\n";
            return 1;
        }
        const nnue::Network* n = nnue::loaded_network();
        for (int i = 0; i < IN; ++i)
            for (int h = 0; h < HID; ++h) ft_w[i * HID + h] = n->ft_weights[i][h] / float(nnue::QA);
        for (int h = 0; h < HID; ++h) ft_b[h] = n->ft_bias[h] / float(nnue::QA);
        for (int b = 0; b < BKT; ++b) {
            for (int h = 0; h < 2 * HID; ++h) out_w[b * 2 * HID + h] = n->out_weights[b][h] / float(nnue::QB);
            out_b[b] = n->out_bias[b] / float(nnue::QA * nnue::QB);
        }
        std::cout << "Warm-started from " << init_net;
        if (!val_ds.empty()) {
            std::cout << " (val MSE "
                      << eval_mse(val_ds, ft_w, ft_b, out_w, out_b) << ")";
        } else {
            std::cout << " (validation MSE unavailable)";
        }
        std::cout << "\n" << std::flush;
    }

    // Keep the best held-out checkpoint, including the original warm start.
    // This prevents a later epoch or SWA average from replacing a better model
    // merely because training loss continued to decrease.
    std::vector<float> best_ft_w, best_ft_b, best_out_w, best_out_b;
    double best_val_mse = std::numeric_limits<double>::infinity();
    int best_epoch = 0; // 0 denotes the initial/warm-start weights; -1 denotes SWA.
    std::string best_checkpoint = init_net.empty() ? "initial weights" : "warm start";
    if (!val_ds.empty()) {
        best_val_mse = eval_mse(val_ds, ft_w, ft_b, out_w, out_b);
        best_ft_w = ft_w;
        best_ft_b = ft_b;
        best_out_w = out_w;
        best_out_b = out_b;
    }

    std::vector<float> acc_s(HID), acc_o(HID), act_s(HID), act_o(HID), d_acc_s(HID), d_acc_o(HID);

    for (int ep = 1; ep <= epochs; ++ep) {
        std::shuffle(order.begin(), order.end(), rng);
        double epoch_loss = 0.0;
        // Cosine annealing LR
        double progress = static_cast<double>(ep - 1) / std::max(1, epochs - 1);
        double cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + std::cos(3.141592653589793 * progress)));

        for (size_t start = 0; start < order.size(); start += batch_size) {
            size_t end = std::min(order.size(), start + batch_size);
            float inv_bs = 1.0f / static_cast<float>(end - start);

            std::fill(g_ft_w.begin(), g_ft_w.end(), 0.0f);
            std::fill(g_ft_b.begin(), g_ft_b.end(), 0.0f);
            std::fill(g_out_w.begin(), g_out_w.end(), 0.0f);
            std::fill(g_out_b.begin(), g_out_b.end(), 0.0f);

            for (size_t idx = start; idx < end; ++idx) {
                const Sample& s = train_ds[order[idx]];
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

                const float* ow = &out_w[bkt * 2 * HID];
                float pred = out_b[bkt];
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

            ++step;
            float bc1 = 1.0f - std::pow(beta1, static_cast<float>(step));
            float bc2 = 1.0f - std::pow(beta2, static_cast<float>(step));
            float step_lr = static_cast<float>(cur_lr) * std::sqrt(bc2) / bc1;

            auto adam_upd = [&](std::vector<float>& w, std::vector<float>& m, std::vector<float>& v,
                                const std::vector<float>& g, float clip, float wd) {
                for (size_t i = 0; i < w.size(); ++i) {
                    m[i] = beta1 * m[i] + (1.0f - beta1) * g[i];
                    v[i] = beta2 * v[i] + (1.0f - beta2) * g[i] * g[i];
                    w[i] -= step_lr * (m[i] / (std::sqrt(v[i]) + eps) + wd * w[i]);
                    w[i] = std::clamp(w[i], -clip, clip);
                }
            };

            adam_upd(ft_w,  ft_m,  ft_v,  g_ft_w,  1.98f, 1e-4f);
            adam_upd(ft_b,  ft_bm, ft_bv, g_ft_b,  1.98f, 0.0f);
            adam_upd(out_w, out_m, out_v, g_out_w, 1.98f, 1e-4f);
            adam_upd(out_b, out_bm, out_bv, g_out_b, 8.0f, 0.0f);
        }

        // Accumulate SWA over last 5 epochs
        if (ep > epochs - 5) {
            ++swa_count;
            for (size_t i = 0; i < ft_w.size(); ++i) swa_ft_w[i] += ft_w[i];
            for (size_t i = 0; i < ft_b.size(); ++i) swa_ft_b[i] += ft_b[i];
            for (size_t i = 0; i < out_w.size(); ++i) swa_out_w[i] += out_w[i];
            for (size_t i = 0; i < out_b.size(); ++i) swa_out_b[i] += out_b[i];
        }

        const double epoch_val_mse = val_ds.empty()
            ? std::numeric_limits<double>::infinity()
            : eval_mse(val_ds, ft_w, ft_b, out_w, out_b);
        if (!val_ds.empty() && epoch_val_mse < best_val_mse) {
            best_val_mse = epoch_val_mse;
            best_epoch = ep;
            best_checkpoint = "epoch " + std::to_string(ep);
            best_ft_w = ft_w;
            best_ft_b = ft_b;
            best_out_w = out_w;
            best_out_b = out_b;
        }

        if (ep == 1 || ep % 5 == 0 || ep == epochs) {
            const double tr_mse =
                epoch_loss / static_cast<double>(train_ds.size());
            std::cout << "Epoch " << ep << "/" << epochs
                      << " | Train MSE: " << tr_mse;
            if (!val_ds.empty()) {
                std::cout << " | Val MSE: " << epoch_val_mse;
            } else {
                std::cout << " | Val MSE: n/a";
            }
            std::cout << "\n" << std::flush;
        }
    }

    // Finalize SWA weights and compare them against every epoch and the
    // original warm start on the held-out split.
    if (swa_count > 0) {
        const float inv = 1.0f / static_cast<float>(swa_count);
        for (auto& x : swa_ft_w) x *= inv;
        for (auto& x : swa_ft_b) x *= inv;
        for (auto& x : swa_out_w) x *= inv;
        for (auto& x : swa_out_b) x *= inv;

        std::cout << "SWA (" << swa_count << " epochs)";
        if (!val_ds.empty()) {
            const double swa_val_mse =
                eval_mse(val_ds, swa_ft_w, swa_ft_b, swa_out_w, swa_out_b);
            std::cout << " Val MSE: " << swa_val_mse;
            if (swa_val_mse < best_val_mse) {
                best_val_mse = swa_val_mse;
                best_epoch = -1;
                best_checkpoint = "SWA";
                best_ft_w = swa_ft_w;
                best_ft_b = swa_ft_b;
                best_out_w = swa_out_w;
                best_out_b = swa_out_b;
            }
        } else {
            std::cout << " Val MSE: n/a";
            ft_w.swap(swa_ft_w);
            ft_b.swap(swa_ft_b);
            out_w.swap(swa_out_w);
            out_b.swap(swa_out_b);
        }
        std::cout << "\n" << std::flush;
    }

    if (!val_ds.empty()) {
        ft_w.swap(best_ft_w);
        ft_b.swap(best_ft_b);
        out_w.swap(best_out_w);
        out_b.swap(best_out_b);
        std::cout << "Selected validation checkpoint: " << best_checkpoint
                  << " (MSE " << best_val_mse << ")\n" << std::flush;
    }

    nnue::Network qnet{};
    qnet.hidden_size = HID;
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
    if (!nnue::load_network(out_path, true)) {
        std::cerr << "Error: saved NNUE network could not be reloaded for runtime validation.\n";
        return 1;
    }

    if (!val_ds.empty()) {
        double quantized_loss = 0.0;
        for (const auto& smp : val_ds) {
            Board position;
            position.set_raw(smp.bp, smp.wp, smp.kings, smp.side, 0);
            const int quantized_score = nnue::evaluate(position);
            const double prediction = sigmoid(
                static_cast<double>(quantized_score) * k_scale
            );
            const double target =
                (1.0 - wdl_blend) * sigmoid(static_cast<double>(smp.score) * k_scale) +
                wdl_blend * 0.5 * (static_cast<double>(smp.result) + 1.0);
            const double diff = prediction - target;
            quantized_loss += diff * diff;
        }
        quantized_loss /= static_cast<double>(val_ds.size());
        std::cout << "Quantized runtime validation MSE: "
                  << quantized_loss << "\n";
    } else {
        std::cout << "Quantized runtime validation MSE: n/a\n";
    }

    std::cout << "Saved quantized AEGISCK" << (HID == 256 ? "2" : "1")
              << " network to " << out_path << "\n";
    return 0;
}
