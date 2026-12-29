#include "search.hpp"
#include "bitboard.hpp"
#include "book.hpp"
#include "eval.hpp"
#include "movegen.hpp"
#include "solver.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <mutex>
#include <sstream>

namespace checkers {

namespace {

int LMR_TABLE[64][64];
std::once_flag g_lmr_once;

void init_lmr() {
    std::call_once(g_lmr_once, [] {
        for (int d = 0; d < 64; ++d) {
            for (int m = 0; m < 64; ++m) {
                if (d == 0 || m == 0) {
                    LMR_TABLE[d][m] = 0;
                } else {
                    // 1024-scaled fractional LMR
                    double r = 0.65 + std::log(static_cast<double>(d)) * std::log(static_cast<double>(m)) / 2.45;
                    LMR_TABLE[d][m] = static_cast<int>(r * 1024.0);
                }
            }
        }
    });
}

inline void update_history(int16_t& entry, int bonus) {
    constexpr int MAX_H = 16384;
    int clamped = std::clamp(bonus, -MAX_H, MAX_H);
    entry = static_cast<int16_t>(entry + clamped - (static_cast<int>(entry) * std::abs(clamped)) / MAX_H);
}

inline void update_corr(int16_t& entry, int diff, int weight) {
    constexpr int MAX_C = 1024;
    int delta = std::clamp(diff * weight / 16, -256, 256);
    entry = static_cast<int16_t>(entry + delta - (static_cast<int>(entry) * std::abs(delta)) / MAX_C);
}

std::string format_score(int score) {
    if (score > SCORE_WIN_IN_MAX) {
        int plies = SCORE_WIN - score;
        return "mate " + std::to_string((plies + 1) / 2);
    }
    if (score < -SCORE_WIN_IN_MAX) {
        int plies = SCORE_WIN + score;
        return "mate -" + std::to_string((plies + 1) / 2);
    }
    if (score > SCORE_TB_WIN_IN_MAX) {
        return "cp " + std::to_string(20000 + (score - SCORE_TB_WIN_IN_MAX));
    }
    if (score < -SCORE_TB_WIN_IN_MAX) {
        return "cp " + std::to_string(-20000 - (-score - SCORE_TB_WIN_IN_MAX));
    }
    return "cp " + std::to_string(score);
}

} // namespace

Searcher::Searcher(size_t tt_mb, int threads) : tt_(tt_mb) {
    init_lmr();
    set_threads(threads);
}

Searcher::~Searcher() {
    stop();
    {
        std::lock_guard<std::mutex> lk(pool_mtx_);
        pool_exit_ = true;
    }
    pool_cv_.notify_all();
    for (auto& th : helper_threads_) {
        if (th.joinable()) th.join();
    }
}

void Searcher::set_tt_size(size_t mb) {
    tt_.resize(mb);
}

void Searcher::set_threads(int threads) {
    int n = std::clamp(threads, 1, 64);
    if (n == num_threads_ && !workers_.empty()) return;

    // Tear down existing helper threads
    {
        std::lock_guard<std::mutex> lk(pool_mtx_);
        pool_exit_ = true;
    }
    pool_cv_.notify_all();
    for (auto& th : helper_threads_) {
        if (th.joinable()) th.join();
    }
    helper_threads_.clear();
    workers_.clear();

    {
        std::lock_guard<std::mutex> lk(pool_mtx_);
        pool_exit_ = false;
        search_epoch_ = 0;
        active_helpers_ = 0;
    }

    num_threads_ = n;
    for (int i = 0; i < num_threads_; ++i) {
        auto w = std::make_unique<Worker>();
        w->id = i;
        workers_.push_back(std::move(w));
    }
    for (int i = 1; i < num_threads_; ++i) {
        helper_threads_.emplace_back(&Searcher::worker_loop, this, i);
    }
}

void Searcher::set_multipv(int n) { multipv_ = std::clamp(n, 1, 64); }
void Searcher::set_rule40(bool enabled) { rule40_ = enabled; }
void Searcher::set_null_move_pruning(bool enabled) {
    use_null_move_pruning_ = enabled;
}

void Searcher::set_verify_all_null_move_pruning(bool enabled) {
    verify_all_null_move_pruning_ = enabled;
}

void Searcher::set_nmp_diagnostics_enabled(bool enabled) {
    nmp_diagnostics_enabled_ = enabled;
}
void Searcher::set_move_overhead(int ms) { move_overhead_ms_ = std::clamp(ms, 0, 5000); }
void Searcher::set_info_callback(InfoCallback cb) { info_cb_ = std::move(cb); }
void Searcher::clear_tt() { tt_.clear(); }

void Searcher::reset_for_new_game() {
    // Training uses one search thread per worker and calls this only between games.
    stop_flag_.store(false, std::memory_order_relaxed);
    tt_.clear();
    soft_limit_ms_ = 0;
    hard_limit_ms_ = 0;
    node_limit_ = 0;

    for (auto& worker_ptr : workers_) {
        Worker& w = *worker_ptr;
        w.nodes.store(0, std::memory_order_relaxed);
        w.tbhits.store(0, std::memory_order_relaxed);
        w.seldepth = 0;
        std::memset(w.killers, 0, sizeof(w.killers));
        std::memset(w.countermoves, 0, sizeof(w.countermoves));
        std::memset(w.history, 0, sizeof(w.history));
        std::memset(w.pt_history, 0, sizeof(w.pt_history));
        std::memset(w.cap_hist, 0, sizeof(w.cap_hist));
        std::memset(w.cont_hist, 0, sizeof(w.cont_hist));
        std::memset(w.corr_hist, 0, sizeof(w.corr_hist));
        std::memset(w.king_corr_hist, 0, sizeof(w.king_corr_hist));
        std::memset(w.prev_corr_hist, 0, sizeof(w.prev_corr_hist));
        std::memset(w.pv_table, 0, sizeof(w.pv_table));
        std::memset(w.pv_len, 0, sizeof(w.pv_len));
        std::memset(w.static_eval_stack, 0, sizeof(w.static_eval_stack));
        std::memset(w.move_stack, 0, sizeof(w.move_stack));
        std::memset(w.pt_stack, 0, sizeof(w.pt_stack));
        std::memset(w.root_nodes, 0, sizeof(w.root_nodes));
        w.root_tb_fighting = false;
        w.best_move = Move::null_move();
        w.best_score = 0;
        w.completed_depth = 0;
        w.best_pv.clear();
    }
}

void Searcher::stop() { stop_flag_.store(true, std::memory_order_relaxed); }

bool Searcher::should_stop() const {
    return stop_flag_.load(std::memory_order_relaxed);
}

void Searcher::emit_info(const std::string& line) const {
    if (info_cb_) {
        info_cb_(line);
    } else {
        std::cout << line << "\n" << std::flush;
    }
}

void Searcher::check_time(Worker& w) {
    // UCI node limits apply to the aggregate Lazy SMP workload, not only
    // the primary worker. Poll periodically to avoid a contended increment
    // or a full worker scan on every searched node.
    if (node_limit_ > 0) {
        const uint64_t local_nodes = w.nodes.load(std::memory_order_relaxed);
        uint64_t poll_stride = node_limit_ /
            (static_cast<uint64_t>(num_threads_) * 32);
        poll_stride = std::clamp<uint64_t>(poll_stride, 1, 64);

        if ((local_nodes % poll_stride) == 0) {
            uint64_t total_nodes = 0;
            for (const auto& worker : workers_) {
                total_nodes += worker->nodes.load(std::memory_order_relaxed);
            }
            if (total_nodes >= node_limit_) {
                stop_flag_.store(true, std::memory_order_relaxed);
                return;
            }
        }
    }

    // Wall-clock time remains owned by the primary worker.
    if (w.id != 0) return;
    const uint64_t n = w.nodes.load(std::memory_order_relaxed);
    if ((n & 2047u) != 0) return;

    if (hard_limit_ms_ > 0) {
        const auto now = std::chrono::steady_clock::now();
        const int64_t elapsed =
            std::chrono::duration_cast<std::chrono::milliseconds>(
                now - start_time_
            ).count();
        if (elapsed >= hard_limit_ms_) {
            stop_flag_.store(true, std::memory_order_relaxed);
        }
    }
}

inline int Searcher::eval_pos(Worker& w, const Board& b, int ply) {
    if (nnue::is_enabled() && nnue::is_loaded()) {
        int score = w.acc_stack.evaluate(ply, b);
        if (b.quiet_plies() >= 30) {
            int scale = std::max(10, 80 - b.quiet_plies());
            score = (score * scale) / 50;
        }
        return score;
    }
    return eval::evaluate_hce(b);
}

int Searcher::qsearch(Worker& w, Board& b, int alpha, int beta, int ply) {
    w.nodes.store(w.nodes.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
    if (ply > w.seldepth) w.seldepth = ply;
    check_time(w);
    if (should_stop()) return 0;

    if (ply >= MAX_PLY - 1) return eval_pos(w, b, ply);

    // Exact TB probe in quiescence
    if (b.piece_count() <= tb::max_pieces()) {
        tb::WDL wdl = tb::probe(b);
        if (wdl != tb::WDL_UNKNOWN) {
            w.tbhits.store(w.tbhits.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
            return tb::wdl_to_score(wdl, ply);
        }
    }

    const uint64_t key = b.hash();
    const bool is_pv = (beta - alpha > 1);
    TTProbeResult tte = tt_.probe(key, ply);
    if (!is_pv && tte.hit) {
        if (tte.bound == BOUND_EXACT ||
            (tte.bound == BOUND_LOWER && tte.score >= beta) ||
            (tte.bound == BOUND_UPPER && tte.score <= alpha)) {
            return tte.score;
        }
    }

    // Captures are mandatory in checkers. Stand pat is permitted only
    // when no capture exists AND the side to move can make a quiet move.
    if (!has_captures(b)) {
        // A player with no legal moves loses, including at the qsearch horizon.
        if (!has_quiet_moves(b)) return -SCORE_WIN + ply;

        int raw_eval = (tte.hit && tte.static_eval != SCORE_NONE) ? tte.static_eval : eval_pos(w, b, ply);
        const Color us = b.side_to_move();
        const Move prev_mv = (ply > 0) ? w.move_stack[ply - 1] : Move::null_move();
        int prev_corr = (!prev_mv.is_null()) ? w.prev_corr_hist[us][prev_mv.from][prev_mv.to] / 2 : 0;
        int corr = (w.corr_hist[us][b.man_hash() & 4095u] + w.king_corr_hist[us][b.king_hash() & 4095u] + prev_corr) / 8;
        int stand_pat = std::clamp(raw_eval + corr, -SCORE_TB_WIN_IN_MAX + 1, SCORE_TB_WIN_IN_MAX - 1);
        if (tte.hit && std::abs(tte.score) < SCORE_TB_WIN_IN_MAX) {
            if (tte.bound == BOUND_EXACT ||
                (tte.bound == BOUND_LOWER && tte.score > stand_pat) ||
                (tte.bound == BOUND_UPPER && tte.score < stand_pat)) {
                stand_pat = tte.score;
            }
        }
        return stand_pat;
    }

    MoveList& caps = w.qsearch_moves[ply];
    caps.clear();
    generate_captures(b, caps);
    if (caps.empty()) {
        return eval_pos(w, b, ply);
    }

    // Order TT capture first, then multi-jumps, king captures, promotions & capture history
    if (caps.count > 1) {
        const Color us = b.side_to_move();
        const Bitboard kings_bb = b.kings();
        uint16_t tt_mv = tte.hit ? tte.move_packed : 0;
        std::sort(caps.begin(), caps.end(), [tt_mv, kings_bb, us, &w](const Move& a, const Move& b_mv) {
            int ca = (a.packed() == tt_mv ? 10000 : 0) +
                     popcount(a.captured) * 100 + popcount(a.captured & kings_bb) * 60 +
                     (a.is_promo() ? 80 : 0) + w.cap_hist[us][a.from][a.to] / 128;
            int cb = (b_mv.packed() == tt_mv ? 10000 : 0) +
                     popcount(b_mv.captured) * 100 + popcount(b_mv.captured & kings_bb) * 60 +
                     (b_mv.is_promo() ? 80 : 0) + w.cap_hist[us][b_mv.from][b_mv.to] / 128;
            return ca > cb;
        });
    }

    const int orig_alpha = alpha;
    int best_score = -SCORE_INF;
    Move best_move = Move::null_move();
    for (int i = 0; i < caps.count; ++i) {
        w.acc_stack.push_move(ply, b, caps[i]);
        b.make_move(caps[i]);
        tt_.prefetch(b.hash());
        int score = -qsearch(w, b, -beta, -alpha, ply + 1);
        b.unmake_move();

        if (should_stop()) return 0;

        if (score > best_score) {
            best_score = score;
            best_move = caps[i];
            if (score > alpha) {
                alpha = score;
                if (alpha >= beta) {
                    break;
                }
            }
        }
    }

    Bound bnd = (best_score >= beta) ? BOUND_LOWER :
                (best_score > orig_alpha) ? BOUND_EXACT : BOUND_UPPER;
    tt_.store(key, best_move.is_null() ? 0 : best_move.packed(),
              best_score, SCORE_NONE, 0, bnd, ply, is_pv);

    return best_score;
}

int Searcher::negamax(Worker& w, Board& b, int depth, int alpha, int beta, int ply, bool cut_node,
                      bool allow_null,
                      const std::vector<Move>* excluded_root_moves,
                      Move excluded_move,
                      int stack_depth) {
    if (stack_depth < 0 || stack_depth >= MAX_SEARCH_FRAMES) {
        // Defensive backstop: never overrun per-recursion scratch storage.
        return eval_pos(w, b, std::clamp(ply, 0, MAX_PLY - 1));
    }
    Worker::SearchFrame& frame = w.search_frames[stack_depth];
    if (ply < MAX_PLY) w.pv_len[ply] = 0;
    if (ply > w.seldepth) w.seldepth = ply;

    const bool is_root = (ply == 0);
    const bool is_pv = (beta - alpha > 1);
    const bool has_excluded = !excluded_move.is_null();

    check_time(w);
    if (should_stop()) return 0;

    if (!is_root) {
        if (b.is_draw(rule40_, ply)) {
            return SCORE_DRAW;
        }
        if (ply >= MAX_PLY - 1) {
            return eval_pos(w, b, ply);
        }
        // Mate-distance pruning
        alpha = std::max(alpha, -SCORE_WIN + ply);
        beta  = std::min(beta,   SCORE_WIN - ply - 1);
        if (alpha >= beta) return alpha;
    }

    // Exact Retrograde Tablebase Probe (in-search)
    // In TB Fighting Draw / Swindle mode (root already TB draw/loss), let NNUE rank non-losing lines!
    if (!is_root && !has_excluded && b.piece_count() <= tb::max_pieces()) {
        tb::WDL wdl = tb::probe(b);
        if (wdl != tb::WDL_UNKNOWN) {
            w.tbhits.store(w.tbhits.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
            if (!(w.root_tb_fighting && wdl == tb::WDL_DRAW && ply <= 2)) {
                int tb_score = tb::wdl_to_score(wdl, ply);
                if (wdl == tb::WDL_WIN || wdl == tb::WDL_LOSS) {
                    tb_score += std::clamp(eval::material_balance(b) / 32, -20, 20);
                }
                return tb_score;
            }
        }
    }

    const bool in_capture = has_captures(b);

    // Drop into quiescence when depth <= 0
    if (depth <= 0) {
        return qsearch(w, b, alpha, beta, ply);
    }

    w.nodes.store(w.nodes.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);

    // Transposition Table Probe (skip cutoff during singular verification)
    const uint64_t key = b.hash();
    TTProbeResult tte = has_excluded ? TTProbeResult{} : tt_.probe(key, ply);
    bool tt_pv = is_pv || (tte.hit && tte.tt_pv);

    if (!is_root && !is_pv && !has_excluded && tte.hit && tte.depth >= depth) {
        if (tte.bound == BOUND_EXACT ||
            (tte.bound == BOUND_LOWER && tte.score >= beta) ||
            (tte.bound == BOUND_UPPER && tte.score <= alpha)) {
            return tte.score;
        }
    }

    const Color us = b.side_to_move();
    const Move prev_mv   = (ply > 0) ? w.move_stack[ply - 1] : Move::null_move();
    const PieceType prev_pt  = (ply > 0) ? w.pt_stack[ply - 1] : MAN;
    const Move prev2_mv  = (ply > 1) ? w.move_stack[ply - 2] : Move::null_move();
    const PieceType prev2_pt = (ply > 1) ? w.pt_stack[ply - 2] : MAN;

    // Static evaluation (cached in TT when available) + 3-table (Man + King + PrevMove) Correction History
    int raw_eval = (tte.hit && tte.static_eval != SCORE_NONE) ? tte.static_eval : eval_pos(w, b, ply);
    int prev_corr = (!prev_mv.is_null()) ? w.prev_corr_hist[us][prev_mv.from][prev_mv.to] / 2 : 0;
    int corr = (w.corr_hist[us][b.man_hash() & 4095u] + w.king_corr_hist[us][b.king_hash() & 4095u] + prev_corr) / 8;
    int static_eval = std::clamp(raw_eval + corr, -SCORE_TB_WIN_IN_MAX + 1, SCORE_TB_WIN_IN_MAX - 1);
    w.static_eval_stack[ply] = static_eval;

    // TT-Score Static Eval Refinement (tightens eval for RFP/Razoring/Futility/NMP)
    int eval = static_eval;
    if (tte.hit && std::abs(tte.score) < SCORE_TB_WIN_IN_MAX) {
        if (tte.bound == BOUND_EXACT ||
            (tte.bound == BOUND_LOWER && tte.score > eval) ||
            (tte.bound == BOUND_UPPER && tte.score < eval)) {
            eval = tte.score;
        }
    }

    const bool improving = !in_capture && ply >= 2 && static_eval > w.static_eval_stack[ply - 2];
    const bool opp_worsening = !in_capture && ply >= 1 && (static_eval + w.static_eval_stack[ply - 1] < 0);

    // Reverse Futility Pruning (RFP) — quiet non-PV nodes
    if (!is_pv && !in_capture && !has_excluded && depth <= 7 &&
        eval - (improving ? 52 : 76) * depth + (opp_worsening ? 16 : 0) >= beta &&
        eval < SCORE_TB_WIN_IN_MAX) {
        return (eval + beta) / 2;
    }

    // Razoring at depth 1..2
    if (!is_pv && !in_capture && !has_excluded && depth <= 2 && eval + 140 * depth < alpha) {
        int qs = qsearch(w, b, alpha, beta, ply);
        if (qs <= alpha) return qs;
    }

    // Verification-Guarded Null-Move Pruning (middlegame only: >= 5 men guards against tempo/zugzwang)
    if (use_null_move_pruning_ &&
        !is_pv && !in_capture && !has_excluded && allow_null &&
        depth >= 5 && eval >= beta && b.man_count(us) >= 5 &&
        std::abs(beta) < SCORE_TB_WIN_IN_MAX) {
        if (nmp_diagnostics_enabled_) {
            w.nmp_stats.record(NMP_ATTEMPTS, depth, b.piece_count());
        }
        int R = 2 + depth / 4 + std::min(2, (eval - beta) / 180);
        w.move_stack[ply] = Move::null_move();
        w.pt_stack[ply] = MAN;
        w.acc_stack.push_null(ply);
        b.make_null_move();
        tt_.prefetch(b.hash());
        int nsc = -negamax(w, b, std::max(0, depth - R), -beta, -beta + 1, ply + 1,
                           !cut_node, false, nullptr, Move::null_move(), stack_depth + 1);
        b.unmake_null_move();
        if (should_stop()) return 0;

        if (nsc >= beta) {
            if (nmp_diagnostics_enabled_) {
                w.nmp_stats.record(NMP_FAIL_HIGHS, depth, b.piece_count());
            }
            if (nsc >= SCORE_TB_WIN_IN_MAX) nsc = beta;
            if (depth < 10 && !verify_all_null_move_pruning_) {
                if (nmp_diagnostics_enabled_) {
                    w.nmp_stats.record(NMP_CUTOFFS, depth, b.piece_count());
                }
                return nsc;
            }
            // Null-move verification search at high depth
            if (nmp_diagnostics_enabled_) {
                w.nmp_stats.record(
                    NMP_VERIFICATION_SEARCHES, depth, b.piece_count()
                );
            }
            int vsc = negamax(w, b, depth - R, beta - 1, beta, ply, false, false,
                               nullptr, Move::null_move(), stack_depth + 1);
            if (should_stop()) return 0;
            if (vsc >= beta) {
                if (nmp_diagnostics_enabled_) {
                    w.nmp_stats.record(
                        NMP_VERIFICATION_PASSES, depth, b.piece_count()
                    );
                }
                if (nmp_diagnostics_enabled_) {
                    w.nmp_stats.record(
                        NMP_CUTOFFS, depth, b.piece_count()
                    );
                }
                return nsc;
            }
            if (nmp_diagnostics_enabled_) {
                w.nmp_stats.record(
                    NMP_VERIFICATION_REJECTS, depth, b.piece_count()
                );
            }
        }
    }

    // ProbCut (depth >= 5, non-PV, non-excluded): O(1) pre-filter avoids quiet movegen when no promo exists
    const Bitboard pre_promo_rank = (us == BLACK) ? BB_RANK_6 : BB_RANK_1;
    const bool pc_eligible = in_capture || ((b.men(us) & pre_promo_rank) != 0);
    if (!is_pv && !has_excluded && pc_eligible && depth >= 5 && std::abs(beta) < SCORE_TB_WIN_IN_MAX) {
        int pc_beta = beta + 150;
        if (!tte.hit || tte.depth < depth - 3 || tte.score >= pc_beta) {
            MoveList& moves = frame.moves;
            moves.clear();
            if (in_capture) {
                generate_captures(b, moves);
            } else {
                generate_quiets(b, moves);
            }
            for (int i = 0; i < moves.count; ++i) {
                const Move& pm = moves[i];
                if (!pm.is_capture() && !pm.is_promo()) continue;
                w.move_stack[ply] = pm;
                w.pt_stack[ply] = (b.kings() & sq_bb(pm.from)) ? KING : MAN;
                w.acc_stack.push_move(ply, b, pm);
                b.make_move(pm);
                int qsc = -qsearch(w, b, -pc_beta, -pc_beta + 1, ply + 1);
                if (qsc >= pc_beta && !should_stop()) {
                    int psc = -negamax(w, b, depth - 4, -pc_beta, -pc_beta + 1, ply + 1,
                                           !cut_node, true, nullptr, Move::null_move(), stack_depth + 1);
                    if (psc >= pc_beta && !should_stop()) {
                        b.unmake_move();
                        tt_.store(key, pm.packed(), psc, raw_eval, depth - 3, BOUND_LOWER, ply, tt_pv);
                        return psc;
                    }
                }
                b.unmake_move();
                if (should_stop()) return 0;
            }
        }
    }

    // Internal Iterative Reductions (IIR)
    if (depth >= 4 && !has_excluded && (!tte.hit || tte.move_packed == 0)) {
        --depth;
    }

    // Generate legal moves
    MoveList& moves = frame.moves;
    moves.clear();
    if (in_capture) {
        generate_captures(b, moves);
    } else {
        generate_quiets(b, moves);
    }

    if (moves.empty()) {
        return -SCORE_WIN + ply;
    }

    // Score moves for ordering (TT -> King-aware Captures + CapHist -> Promos -> Killers -> CM -> Histories)
    int* scores = frame.scores;
    const Bitboard kings_bb = b.kings();
    const Move cm = (!prev_mv.is_null()) ? w.countermoves[prev_mv.from][prev_mv.to] : Move::null_move();
    bool tt_tactical = false;

    for (int i = 0; i < moves.count; ++i) {
        const Move& m = moves[i];
        if (tte.hit && m.packed() == tte.move_packed) {
            scores[i] = 2000000;
            tt_tactical = m.is_capture() || m.is_promo();
        } else if (m.is_capture()) {
            scores[i] = 1000000 + popcount(m.captured) * 10000 +
                        popcount(m.captured & kings_bb) * 6000 +
                        (m.is_promo() ? 5000 : 0) + w.cap_hist[us][m.from][m.to];
        } else if (m.is_promo()) {
            scores[i] = 900000;
        } else if (m == w.killers[ply][0]) {
            scores[i] = 800000;
        } else if (m == w.killers[ply][1]) {
            scores[i] = 750000;
        } else if (m == cm) {
            scores[i] = 700000;
        } else {
            PieceType pt = (kings_bb & sq_bb(m.from)) ? KING : MAN;
            int h = w.history[us][m.from][m.to] + w.pt_history[us][pt][m.to];
            if (!prev_mv.is_null())  h += w.cont_hist[~us][prev_pt][prev_mv.to][pt][m.to];
            if (!prev2_mv.is_null()) h += w.cont_hist[us][prev2_pt][prev2_mv.to][pt][m.to] / 2;
            scores[i] = h;
        }
    }

    const int forced_ext = (!is_root && !has_excluded && moves.count == 1 && depth < 32) ? 1 : 0;

    int best_score = -SCORE_INF;
    Move best_move = Move::null_move();
    const int orig_alpha = alpha;
    int moves_searched = 0;
    Move* quiets_tried = frame.quiets_tried;
    PieceType* quiets_pt = frame.quiets_pt;
    int& quiets_count = frame.quiets_count;
    Move* caps_tried = frame.caps_tried;
    int& caps_count = frame.caps_count;
    quiets_count = 0;
    caps_count = 0;

    for (int i = 0; i < moves.count; ++i) {
        int best_idx = i;
        for (int j = i + 1; j < moves.count; ++j) {
            if (scores[j] > scores[best_idx]) best_idx = j;
        }
        if (best_idx != i) {
            std::swap(moves[i], moves[best_idx]);
            std::swap(scores[i], scores[best_idx]);
        }

        const Move& m = moves[i];

        if (has_excluded && m == excluded_move) continue;

        if (is_root && excluded_root_moves) {
            bool skip = false;
            for (const Move& ex : *excluded_root_moves) {
                if (ex == m) { skip = true; break; }
            }
            if (skip) continue;
        }

        const bool is_quiet = !m.is_capture() && !m.is_promo();
        const PieceType pt = (kings_bb & sq_bb(m.from)) ? KING : MAN;

        // Late Move Pruning (LMP) & Futility Pruning for quiet moves
        if (!is_root && !is_pv && is_quiet && best_score > -SCORE_TB_WIN_IN_MAX) {
            if (depth <= 6 && moves_searched >= (3 + depth * depth / (improving ? 1 : 2))) {
                continue;
            }
            if (depth <= 4 && eval + 75 * depth + 60 <= alpha) {
                continue;
            }
        }

        int ext = forced_ext;

        // Singular Extensions + Singular Multi-Cut + Negative Singular Extensions
        if (!is_root && !has_excluded && depth >= 6 &&
            tte.hit && m.packed() == tte.move_packed &&
            (tte.bound == BOUND_LOWER || tte.bound == BOUND_EXACT) &&
            tte.depth >= depth - 3 &&
            std::abs(tte.score) < SCORE_TB_WIN_IN_MAX &&
            moves.count > 1) {
            int s_beta = std::max(-SCORE_TB_WIN_IN_MAX + 1, tte.score - 2 * depth);
            int s_depth = (depth - 1) / 2;
            int s_score = negamax(w, b, s_depth, s_beta - 1, s_beta, ply, cut_node, true,
                                  nullptr, m, stack_depth + 1);
            if (should_stop()) return 0;

            if (s_score < s_beta) {
                ext = 1;
                if (!is_pv && s_score < s_beta - 30 && depth < 24) {
                    ext = 2;
                }
            } else if (s_beta >= beta) {
                return s_beta;
            } else if (tte.score >= beta) {
                ext = -1;
            }
        }

        if (ext == 0 && m.is_promo() && depth < 32) {
            ext = 1;
        }

        if (is_quiet && quiets_count < MAX_MOVES) {
            quiets_tried[quiets_count] = m;
            quiets_pt[quiets_count] = pt;
            ++quiets_count;
        } else if (m.is_capture() && caps_count < MAX_MOVES) {
            caps_tried[caps_count++] = m;
        }

        const uint64_t nodes_before = is_root ? w.nodes.load(std::memory_order_relaxed) : 0;

        w.move_stack[ply] = m;
        w.pt_stack[ply] = pt;
        w.acc_stack.push_move(ply, b, m);
        b.make_move(m);
        tt_.prefetch(b.hash());

        int new_depth = std::max(0, depth - 1 + ext);
        int score = 0;

        if (moves_searched == 0) {
            score = -negamax(w, b, new_depth, -beta, -alpha, ply + 1, false, true,
                              nullptr, Move::null_move(), stack_depth + 1);
        } else {
            // Late Move Reductions (LMR)
            int R = 0;
            if (depth >= 2 && moves_searched >= 2 && is_quiet) {
                int r1024 = LMR_TABLE[std::min(depth, 63)][std::min(moves_searched, 63)];
                if (!tt_pv) r1024 += 512;
                if (!improving) r1024 += 384;
                if (opp_worsening) r1024 -= 256;
                if (cut_node) r1024 += 512;
                if (tt_tactical) r1024 += 512;
                int hist_score = w.history[us][m.from][m.to] + w.pt_history[us][pt][m.to] +
                                 (!prev_mv.is_null() ? w.cont_hist[~us][prev_pt][prev_mv.to][pt][m.to] : 0);
                r1024 -= (hist_score * 1024) / 14336;
                R = std::max(0, r1024 / 1024);
                R = std::min(R, new_depth - 1);
            }

            // LMR-Depth History & Futility Leaf Pruning
            int lmr_d = new_depth - R;
            if (!is_root && !is_pv && is_quiet && best_score > -SCORE_TB_WIN_IN_MAX) {
                if (lmr_d <= 2 && moves_searched >= 4 &&
                    w.history[us][m.from][m.to] < -2000 * lmr_d) {
                    b.unmake_move();
                    continue;
                }
                if (lmr_d <= 5 && moves_searched >= 3 && eval + 90 * lmr_d + 85 <= alpha) {
                    b.unmake_move();
                    continue;
                }
            }

            // Null-window scout search
            score = -negamax(w, b, lmr_d, -alpha - 1, -alpha, ply + 1, true, true,
                              nullptr, Move::null_move(), stack_depth + 1);

            // Re-search at deeper/full/shallower depth if reduced search beat alpha
            if (R > 0 && score > alpha) {
                const bool do_deeper    = score > best_score + 45 + 2 * new_depth;
                const bool do_shallower = score < best_score + new_depth;
                int re_depth = std::max(0, new_depth + (do_deeper ? 1 : 0) - (do_shallower ? 1 : 0));
                score = -negamax(w, b, re_depth, -alpha - 1, -alpha, ply + 1, !cut_node, true,
                                  nullptr, Move::null_move(), stack_depth + 1);
            }
            // Full PV re-search if null-window beat alpha
            if (is_pv && score > alpha && score < beta) {
                score = -negamax(w, b, new_depth, -beta, -alpha, ply + 1, false, true,
                                  nullptr, Move::null_move(), stack_depth + 1);
            }
        }

        b.unmake_move();
        if (should_stop()) return 0;

        if (is_root && w.id == 0) {
            w.root_nodes[m.from][m.to] += w.nodes.load(std::memory_order_relaxed) - nodes_before;
        }

        ++moves_searched;

        if (score > best_score) {
            best_score = score;
            best_move = m;

            if (score > alpha) {
                alpha = score;
                if (is_pv && ply < MAX_PLY) {
                    w.pv_table[ply][0] = m;
                    int child_len = (ply + 1 < MAX_PLY) ? w.pv_len[ply + 1] : 0;
                    int copy_len = std::min(child_len, MAX_PLY - ply - 1);
                    for (int k = 0; k < copy_len; ++k) {
                        w.pv_table[ply][k + 1] = w.pv_table[ply + 1][k];
                    }
                    w.pv_len[ply] = copy_len + 1;
                }

                if (alpha >= beta) {
                    int bonus = std::min(2000, depth * depth * 12 + depth * 20);
                    if (is_quiet) {
                        if (w.killers[ply][0] != m) {
                            w.killers[ply][1] = w.killers[ply][0];
                            w.killers[ply][0] = m;
                        }
                        if (!prev_mv.is_null()) {
                            w.countermoves[prev_mv.from][prev_mv.to] = m;
                        }
                        update_history(w.history[us][m.from][m.to], bonus);
                        update_history(w.pt_history[us][pt][m.to], bonus);
                        if (!prev_mv.is_null())  update_history(w.cont_hist[~us][prev_pt][prev_mv.to][pt][m.to], bonus);
                        if (!prev2_mv.is_null()) update_history(w.cont_hist[us][prev2_pt][prev2_mv.to][pt][m.to], bonus / 2);
                        for (int q = 0; q < quiets_count - 1; ++q) {
                            update_history(w.history[us][quiets_tried[q].from][quiets_tried[q].to], -bonus);
                            update_history(w.pt_history[us][quiets_pt[q]][quiets_tried[q].to], -bonus);
                            if (!prev_mv.is_null()) {
                                update_history(w.cont_hist[~us][prev_pt][prev_mv.to][quiets_pt[q]][quiets_tried[q].to], -bonus);
                            }
                            if (!prev2_mv.is_null()) {
                                update_history(w.cont_hist[us][prev2_pt][prev2_mv.to][quiets_pt[q]][quiets_tried[q].to], -bonus / 2);
                            }
                        }
                    } else {
                        if (m.is_capture()) {
                            update_history(w.cap_hist[us][m.from][m.to], bonus);
                            for (int c = 0; c < caps_count - 1; ++c) {
                                update_history(w.cap_hist[us][caps_tried[c].from][caps_tried[c].to], -bonus);
                            }
                        }
                        if (quiets_count > 0) {
                            int malus = std::min(1200, depth * depth * 8);
                            for (int q = 0; q < quiets_count; ++q) {
                                update_history(w.history[us][quiets_tried[q].from][quiets_tried[q].to], -malus);
                                update_history(w.pt_history[us][quiets_pt[q]][quiets_tried[q].to], -malus);
                            }
                        }
                    }
                    break;
                }
            }
        }
    }

    if (moves_searched == 0 && has_excluded) {
        return alpha;
    }

    // Update 3-Table (Man-Structure + King-Structure + PrevMove) Correction History
    if (!has_excluded && !in_capture && (best_move.is_null() || !best_move.is_capture()) &&
        std::abs(best_score) < SCORE_TB_WIN_IN_MAX) {
        bool valid_corr = (best_score > orig_alpha && best_score < beta) ||
                          (best_score >= beta && best_score > static_eval) ||
                          (best_score <= orig_alpha && best_score < static_eval);
        if (valid_corr) {
            int weight = std::min(16, 1 + depth);
            int diff = best_score - static_eval;
            update_corr(w.corr_hist[us][b.man_hash() & 4095u], diff, weight);
            update_corr(w.king_corr_hist[us][b.king_hash() & 4095u], diff, weight);
            if (!prev_mv.is_null()) {
                update_corr(w.prev_corr_hist[us][prev_mv.from][prev_mv.to], diff, weight);
            }
        }
    }

    // Store in Transposition Table
    if (!excluded_root_moves && !has_excluded) {
        Bound bnd = (best_score >= beta) ? BOUND_LOWER :
                    (best_score > orig_alpha) ? BOUND_EXACT : BOUND_UPPER;
        tt_.store(key, best_move.is_null() ? 0 : best_move.packed(),
                  best_score, raw_eval, depth, bnd, ply, tt_pv);
    }

    return best_score;
}

void Searcher::worker_loop(int worker_idx) {
    uint64_t seen_epoch = 0;
    while (true) {
        Board root_copy;
        int max_d = 64;
        {
            std::unique_lock<std::mutex> lk(pool_mtx_);
            pool_cv_.wait(lk, [&]() {
                return pool_exit_ || search_epoch_ != seen_epoch;
            });
            if (pool_exit_) return;
            seen_epoch = search_epoch_;
            root_copy = helper_root_;
            max_d = helper_max_depth_;
        }

        Worker& w = *workers_[worker_idx];
        w.nodes.store(0, std::memory_order_relaxed);
        w.tbhits.store(0, std::memory_order_relaxed);
        w.seldepth = 0;
        w.best_move = Move::null_move();
        w.best_score = 0;
        w.completed_depth = 0;
        w.best_pv.clear();
        w.acc_stack.reset_root(root_copy);

        // Diversified Lazy SMP depth schedule
        for (int d = 1 + (worker_idx & 1); d <= max_d && !should_stop(); d += 1) {
            int sc = negamax(w, root_copy, d, -SCORE_INF, SCORE_INF, 0, false);
            if (!should_stop() && w.pv_len[0] > 0) {
                w.best_move = w.pv_table[0][0];
                w.best_score = sc;
                w.completed_depth = d;
                w.best_pv.assign(w.pv_table[0], w.pv_table[0] + w.pv_len[0]);
            }
        }

        {
            std::lock_guard<std::mutex> lk(pool_mtx_);
            if (--active_helpers_ == 0) {
                done_cv_.notify_all();
            }
        }
    }
}

SearchResult Searcher::search(Board& root, const SearchLimits& limits) {
    SearchResult res;
    start_time_ = std::chrono::steady_clock::now();
    stop_flag_.store(false, std::memory_order_relaxed);
    tt_.new_search();
    if (nmp_diagnostics_enabled_) {
        for (auto& wp : workers_) wp->nmp_stats.reset();
    }

    MoveList root_moves;
    generate_moves(root, root_moves);
    if (root_moves.empty()) {
        res.score = -SCORE_WIN;
        return res;
    }

    // Root exact tablebase status
    if (root.piece_count() <= tb::max_pieces()) {
        res.root_tb = tb::probe(root);
    }

    // Opening book probe (single-PV non-infinite play)
    if (multipv_ == 1 && !limits.infinite && limits.max_nodes == 0 && limits.max_depth >= 12) {
        Move bm;
        if (book::probe(root, bm)) {
            res.best_move = bm;
            res.pv = {bm};
            res.depth = 1;
            res.elapsed_ms = 0;
            if (!limits.silent) {
                emit_info("info depth 1 score cp 0 nodes 1 pv " + bm.to_pdn());
            }
            return res;
        }
    }

    // Compute time budget
    soft_limit_ms_ = 0;
    hard_limit_ms_ = 0;
    node_limit_ = limits.max_nodes;

    if (!limits.infinite) {
        if (limits.movetime_ms > 0) {
            soft_limit_ms_ = limits.movetime_ms;
            hard_limit_ms_ = limits.movetime_ms;
        } else {
            int rem = (root.side_to_move() == BLACK) ? limits.btime_ms : limits.wtime_ms;
            int inc = (root.side_to_move() == BLACK) ? limits.binc_ms  : limits.winc_ms;
            if (rem > 0) {
                int avail = std::max(10, rem - move_overhead_ms_);
                int mtg = std::clamp(32 - root.game_ply() / 4, 14, 32);
                int soft = avail / mtg + (inc * 3) / 4;
                int hard = std::min(avail / 2, soft * 3);
                soft_limit_ms_ = std::max(5, std::min(soft, avail / 3));
                hard_limit_ms_ = std::max<int64_t>(soft_limit_ms_, std::max(10, hard));
            }
        }
    }

    // Fast exit when only 1 legal move exists (very common in checkers!)
    if (root_moves.count == 1 && !limits.infinite && limits.movetime_ms == 0 &&
        limits.max_nodes == 0 && (limits.btime_ms > 0 || limits.wtime_ms > 0)) {
        res.best_move = root_moves[0];
        res.pv = {root_moves[0]};
        res.depth = 1;
        res.nodes = 1;
        res.score = eval::evaluate(root);
        if (!limits.silent) {
            emit_info("info depth 1 seldepth 1 score " + format_score(res.score) +
                      " nodes 1 time 0 pv " + res.best_move.to_pdn());
        }
        return res;
    }

    // Root WDL-optimal move filtering when in exact tablebase
    std::vector<Move> tb_excluded;
    if (res.root_tb != tb::WDL_UNKNOWN && multipv_ == 1) {
        tb::WDL target_child = (res.root_tb == tb::WDL_WIN) ? tb::WDL_LOSS :
                               (res.root_tb == tb::WDL_DRAW) ? tb::WDL_DRAW : tb::WDL_UNKNOWN;
        if (target_child != tb::WDL_UNKNOWN) {
            int kept = 0;
            for (int i = 0; i < root_moves.count; ++i) {
                root.make_move(root_moves[i]);
                tb::WDL cw = tb::probe(root);
                root.unmake_move();
                if (cw != target_child) {
                    tb_excluded.push_back(root_moves[i]);
                } else {
                    ++kept;
                }
            }
            if (kept == 0) tb_excluded.clear(); // safety fallback
        }
    }

    // Reset main worker
    Worker& main_w = *workers_[0];
    main_w.nodes.store(0, std::memory_order_relaxed);
    main_w.tbhits.store(0, std::memory_order_relaxed);
    main_w.seldepth = 0;
    main_w.best_move = root_moves[0];
    main_w.best_score = 0;
    main_w.completed_depth = 0;
    main_w.best_pv = {root_moves[0]};
    std::memset(main_w.root_nodes, 0, sizeof(main_w.root_nodes));
    main_w.root_tb_fighting = (res.root_tb == tb::WDL_DRAW || res.root_tb == tb::WDL_LOSS);
    main_w.acc_stack.reset_root(root);

    // Clear previous-search helper counts before waking the SMP pool. The
    // aggregate node-limit poll may inspect every worker as soon as the
    // main search starts.
    for (std::size_t i = 1; i < workers_.size(); ++i) {
        workers_[i]->nodes.store(0, std::memory_order_relaxed);
        workers_[i]->tbhits.store(0, std::memory_order_relaxed);
    }

    const int max_d = std::clamp(limits.max_depth, 1, MAX_PLY - 2);
    const int k_pv = std::min(multipv_, root_moves.count);

    // Wake Lazy SMP helper threads (for MultiPV == 1)
    const bool use_helpers = (num_threads_ > 1 && k_pv == 1);
    if (use_helpers) {
        std::lock_guard<std::mutex> lk(pool_mtx_);
        helper_root_ = root;
        helper_max_depth_ = max_d;
        active_helpers_ = num_threads_ - 1;
        ++search_epoch_;
        pool_cv_.notify_all();
    }

    int prev_score = 0;
    std::vector<PVLine> last_multipv;

    // Iterative Deepening Loop
    for (int d = 1; d <= max_d; ++d) {
        std::vector<Move> excluded = tb_excluded;
        std::vector<PVLine> cur_multipv;
        bool aborted = false;

        for (int pv_idx = 0; pv_idx < k_pv; ++pv_idx) {
            int score = 0;
            if (d >= 5 && k_pv == 1 && std::abs(prev_score) < SCORE_TB_WIN_IN_MAX) {
                // Aspiration Windows
                int delta = 18;
                int alpha = prev_score - delta;
                int beta  = prev_score + delta;
                while (true) {
                    score = negamax(main_w, root, d, alpha, beta, 0, false, true,
                                    excluded.empty() ? nullptr : &excluded);
                    if (should_stop()) { aborted = true; break; }
                    if (score <= alpha) {
                        beta = (alpha + beta) / 2;
                        alpha = std::max(-SCORE_INF, score - delta);
                    } else if (score >= beta) {
                        beta = std::min(SCORE_INF, score + delta);
                    } else {
                        break;
                    }
                    delta += delta / 2 + 8;
                    if (delta > 1200) {
                        alpha = -SCORE_INF;
                        beta = SCORE_INF;
                    }
                }
            } else {
                score = negamax(main_w, root, d, -SCORE_INF, SCORE_INF, 0, false, true,
                                excluded.empty() ? nullptr : &excluded);
                if (should_stop()) aborted = true;
            }

            if (aborted) break;

            PVLine line;
            line.score = score;
            line.depth = d;
            line.seldepth = main_w.seldepth;
            if (main_w.pv_len[0] > 0) {
                line.moves.assign(main_w.pv_table[0], main_w.pv_table[0] + main_w.pv_len[0]);
                excluded.push_back(line.moves[0]);
            }
            cur_multipv.push_back(std::move(line));
        }

        if (aborted) break;

        if (!cur_multipv.empty() && !cur_multipv[0].moves.empty()) {
            last_multipv = cur_multipv;
            prev_score = cur_multipv[0].score;
            main_w.best_move = cur_multipv[0].moves[0];
            main_w.best_score = cur_multipv[0].score;
            main_w.completed_depth = d;
            main_w.best_pv = cur_multipv[0].moves;
        }

        auto now = std::chrono::steady_clock::now();
        int64_t elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time_).count();

        uint64_t total_nodes = 0;
        uint64_t total_tbhits = 0;
        for (const auto& wp : workers_) {
            total_nodes += wp->nodes.load(std::memory_order_relaxed);
            total_tbhits += wp->tbhits.load(std::memory_order_relaxed);
        }
        uint64_t nps = (elapsed > 0) ? (total_nodes * 1000ULL / static_cast<uint64_t>(elapsed)) : total_nodes;

        if (!limits.silent) {
            for (size_t i = 0; i < cur_multipv.size(); ++i) {
                std::ostringstream oss;
                oss << "info depth " << d
                    << " seldepth " << cur_multipv[i].seldepth;
                if (k_pv > 1) oss << " multipv " << (i + 1);
                oss << " score " << format_score(cur_multipv[i].score)
                    << " nodes " << total_nodes
                    << " nps " << nps
                    << " tbhits " << total_tbhits
                    << " hashfull " << tt_.hashfull()
                    << " time " << elapsed
                    << " pv";
                for (const Move& mv : cur_multipv[i].moves) {
                    oss << ' ' << mv.to_pdn();
                }

                // MultiPV-1 diagnostics, aggregated across all workers.
                if (i == 0 && nmp_diagnostics_enabled_) {
                    static constexpr const char* event_names[] = {
                        "attempts",
                        "fail_highs",
                        "cutoffs",
                        "verification_searches",
                        "verification_passes",
                        "verification_rejects"
                    };

                    static constexpr const char* depth_labels[] = {
                        "5_6", "7_9", "10_13", "14_19", "20_plus"
                    };

                    static constexpr const char* piece_labels[] = {
                        "5_8", "9_12", "13_16", "17_20", "21_plus"
                    };

                    for (std::size_t event = 0;
                         event < NMP_EVENT_COUNT; ++event) {
                        uint64_t value = 0;
                        for (const auto& wp : workers_) {
                            value += wp->nmp_stats.total.counts[event].load(
                                std::memory_order_relaxed
                            );
                        }
                        oss << " nmp_" << event_names[event] << ' ' << value;
                    }

                    for (std::size_t bucket = 0;
                         bucket < NMP_BUCKET_COUNT; ++bucket) {
                        for (std::size_t event = 0;
                             event < NMP_EVENT_COUNT; ++event) {
                            uint64_t value = 0;
                            for (const auto& wp : workers_) {
                                value += wp->nmp_stats.by_depth[bucket]
                                    .counts[event].load(std::memory_order_relaxed);
                            }
                            if (value != 0) {
                                oss << " nmp_depth_" << depth_labels[bucket]
                                    << '_' << event_names[event] << ' ' << value;
                            }
                        }
                    }

                    for (std::size_t bucket = 0;
                         bucket < NMP_BUCKET_COUNT; ++bucket) {
                        for (std::size_t event = 0;
                             event < NMP_EVENT_COUNT; ++event) {
                            uint64_t value = 0;
                            for (const auto& wp : workers_) {
                                value += wp->nmp_stats.by_piece_count[bucket]
                                    .counts[event].load(std::memory_order_relaxed);
                            }
                            if (value != 0) {
                                oss << " nmp_pieces_" << piece_labels[bucket]
                                    << '_' << event_names[event] << ' ' << value;
                            }
                        }
                    }
                }

                emit_info(oss.str());
            }
        }

        // Best-Move Node-Fraction Time Management (NodeTM) for clock games
        if (soft_limit_ms_ > 0) {
            int64_t eff_soft = soft_limit_ms_;
            if (limits.movetime_ms == 0 && d >= 6 && !main_w.best_move.is_null()) {
                uint64_t main_n = std::max<uint64_t>(1, main_w.nodes.load(std::memory_order_relaxed));
                uint64_t bm_n = main_w.root_nodes[main_w.best_move.from][main_w.best_move.to];
                double frac = static_cast<double>(bm_n) / static_cast<double>(main_n);
                double scale = std::clamp(1.45 - frac * 1.15, 0.55, 1.45);
                eff_soft = static_cast<int64_t>(static_cast<double>(soft_limit_ms_) * scale);
                eff_soft = std::min(eff_soft, hard_limit_ms_);
            }
            if (elapsed >= eff_soft) {
                break;
            }
        }
        // Early stop on forced win found
        if (!limits.infinite && k_pv == 1 && d >= 6 && std::abs(prev_score) > SCORE_WIN_IN_MAX) {
            break;
        }
    }

    // Stop and wait for Lazy SMP helpers
    stop_flag_.store(true, std::memory_order_relaxed);
    if (use_helpers) {
        std::unique_lock<std::mutex> lk(pool_mtx_);
        done_cv_.wait(lk, [&]() { return active_helpers_ == 0; });
    }

    // Aggregate nodes & thread voting
    uint64_t total_nodes = 0;
    uint64_t total_tbhits = 0;
    const Worker* best_w = workers_[0].get();
    for (const auto& wp : workers_) {
        total_nodes += wp->nodes.load(std::memory_order_relaxed);
        total_tbhits += wp->tbhits.load(std::memory_order_relaxed);
        if (use_helpers && !wp->best_move.is_null() &&
            (wp->completed_depth > best_w->completed_depth ||
             (wp->completed_depth == best_w->completed_depth && wp->best_score > best_w->best_score))) {
            best_w = wp.get();
        }
    }

    auto end_time = std::chrono::steady_clock::now();
    res.best_move  = best_w->best_move.is_null() ? root_moves[0] : best_w->best_move;
    res.score      = best_w->best_score;
    res.depth      = best_w->completed_depth;
    res.seldepth   = main_w.seldepth;
    res.nodes      = total_nodes;
    res.tbhits     = total_tbhits;
    res.elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time_).count();
    res.pv         = best_w->best_pv.empty() ? std::vector<Move>{res.best_move} : best_w->best_pv;
    res.multipv    = last_multipv;
    return res;
}

SolverResult Searcher::solve(Board& root, int max_depth, int movetime_ms) {
    SolverResult sr;

    // 1. Run true Depth-First Proof-Number Search (df-pn) anchored by exact retrograde TB
    int dfpn_budget = std::max(200, (movetime_ms * 2) / 3);
    DfpnSolver dfpn(1u << 18); // 256K entries (~6 MB, WASM-friendly)
    DfpnResult dr = dfpn.solve(root, dfpn_budget, 2500000);

    if (dr.outcome != tb::WDL_UNKNOWN) {
        sr.outcome    = dr.outcome;
        sr.best_move  = dr.best_move;
        sr.depth      = dr.max_ply_reached;
        sr.nodes      = dr.nodes;
        sr.tbhits     = dr.tbhits;
        sr.elapsed_ms = dr.elapsed_ms;
        sr.pv         = dr.pv;
        return sr;
    }

    // 2. Fallback to deep alpha-beta search for best practical move & TB-horizon score
    int rem_ms = std::max(100, movetime_ms - static_cast<int>(dr.elapsed_ms));
    SearchLimits lim;
    lim.max_depth = max_depth;
    lim.movetime_ms = rem_ms;
    lim.silent = true;

    SearchResult res = search(root, lim);
    sr.best_move  = res.best_move;
    sr.depth      = res.depth;
    sr.nodes      = dr.nodes + res.nodes;
    sr.tbhits     = dr.tbhits + res.tbhits;
    sr.pv         = res.pv;
    sr.elapsed_ms = dr.elapsed_ms + res.elapsed_ms;

    if (res.score >= SCORE_TB_WIN_IN_MAX) {
        sr.outcome = tb::WDL_WIN;
    } else if (res.score <= -SCORE_TB_WIN_IN_MAX) {
        sr.outcome = tb::WDL_LOSS;
    } else if (res.tbhits > 0 && res.score == SCORE_DRAW) {
        sr.outcome = tb::WDL_DRAW;
    } else {
        sr.outcome = tb::WDL_UNKNOWN;
    }
    return sr;
}

} // namespace checkers
