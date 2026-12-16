#include "solver.hpp"
#include "movegen.hpp"

#include <algorithm>
#include <chrono>

namespace checkers {

namespace {

inline int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline uint32_t sat_add(uint32_t a, uint32_t b) {
    if (a >= 1000000000u || b >= 1000000000u) return 1000000000u;
    uint64_t s = static_cast<uint64_t>(a) + static_cast<uint64_t>(b);
    return s >= 1000000000u ? 1000000000u : static_cast<uint32_t>(s);
}

} // namespace

DfpnSolver::DfpnSolver(size_t tt_entries) {
    size_t pow2 = 1;
    while ((pow2 << 1) <= tt_entries) pow2 <<= 1;
    tt_.resize(pow2);
    mask_ = pow2 - 1;
}

void DfpnSolver::clear_tt() {
    ++gen_;
    if (gen_ == 0) {
        for (auto& e : tt_) e.key = 0;
        gen_ = 1;
    }
}

void DfpnSolver::lookup(uint64_t key, uint32_t& phi, uint32_t& delta, uint16_t& best_mv) const {
    const PnEntry& e = tt_[key & mask_];
    if (e.key == key && e.generation == gen_) {
        phi = e.phi;
        delta = e.delta;
        best_mv = e.best_move;
    } else {
        phi = 1;
        delta = 1;
        best_mv = 0;
    }
}

void DfpnSolver::store(uint64_t key, uint32_t phi, uint32_t delta, uint16_t best_mv) {
    PnEntry& e = tt_[key & mask_];
    e.key = key;
    e.phi = phi;
    e.delta = delta;
    e.best_move = best_mv;
    e.generation = gen_;
}

bool DfpnSolver::time_up() const {
    if (aborted_) return true;
    if (node_limit_ > 0 && nodes_ >= node_limit_) return true;
    if ((nodes_ & 1023u) == 0 && deadline_ms_ > 0 && now_ms() >= deadline_ms_) {
        return true;
    }
    return false;
}

bool DfpnSolver::eval_leaf(const Board& b, Color attacker, int ply, uint32_t& phi, uint32_t& delta) {
    const bool is_or = (b.side_to_move() == attacker);

    // Draw by 40-move rule or repetition -> attacker cannot force a win
    if (ply > 0 && b.is_draw(true, ply)) {
        // Attacker fails to win: at OR node (phi=INF, delta=0), at AND node (phi=0, delta=INF)
        if (is_or) { phi = INF_PN; delta = 0; }
        else       { phi = 0;      delta = INF_PN; }
        return true;
    }

    // Exact retrograde tablebase oracle!
    if (b.piece_count() <= tb::max_pieces()) {
        tb::WDL w = tb::probe(b);
        if (w != tb::WDL_UNKNOWN) {
            ++tbhits_;
            bool attacker_wins = (is_or && w == tb::WDL_WIN) || (!is_or && w == tb::WDL_LOSS);
            if (is_or) {
                phi   = attacker_wins ? 0 : INF_PN;
                delta = attacker_wins ? INF_PN : 0;
            } else {
                phi   = attacker_wins ? INF_PN : 0;
                delta = attacker_wins ? 0 : INF_PN;
            }
            return true;
        }
    }

    return false;
}

void DfpnSolver::mid(Board& b, Color attacker, uint32_t th_phi, uint32_t th_delta, int ply) {
    if (ply > max_ply_) max_ply_ = ply;
    ++nodes_;
    if (time_up()) {
        aborted_ = true;
        return;
    }

    const uint64_t key = b.hash();
    uint32_t cur_phi = 1, cur_delta = 1;
    uint16_t best_mv = 0;
    lookup(key, cur_phi, cur_delta, best_mv);

    if (th_phi <= cur_phi || th_delta <= cur_delta) {
        return;
    }

    // Leaf / TB evaluation
    uint32_t leaf_phi = 1, leaf_delta = 1;
    if (eval_leaf(b, attacker, ply, leaf_phi, leaf_delta)) {
        store(key, leaf_phi, leaf_delta, 0);
        return;
    }

    MoveList moves;
    generate_moves(b, moves);
    if (moves.empty()) {
        // Side to move loses immediately!
        // At OR node: attacker loses -> phi=INF, delta=0.
        // At AND node: defender loses -> attacker wins -> phi=INF, delta=0!
        // Notice in negamax df-pn, side-to-move losing ALWAYS means (phi=INF, delta=0)!
        store(key, INF_PN, 0, 0);
        return;
    }

    if (ply >= MAX_PLY - 4) {
        // Depth safety cap: treat as unproven (1, 1)
        return;
    }

    // Store temporary cycle-guard (prevent infinite loops in graph history)
    store(key, th_phi, th_delta, best_mv);

    while (!aborted_) {
        // Evaluate all children using TT + instant leaf/TB checks
        uint32_t min_delta = INF_PN;
        uint32_t second_delta = INF_PN;
        uint32_t sum_phi = 0;
        int best_idx = 0;
        uint32_t best_child_phi = 1;

        for (int i = 0; i < moves.count; ++i) {
            b.make_move(moves[i]);
            uint32_t c_phi = 1, c_delta = 1;
            uint16_t dummy = 0;
            if (!eval_leaf(b, attacker, ply + 1, c_phi, c_delta)) {
                lookup(b.hash(), c_phi, c_delta, dummy);
            }
            b.unmake_move();

            sum_phi = sat_add(sum_phi, c_phi);
            if (c_delta < min_delta) {
                second_delta = min_delta;
                min_delta = c_delta;
                best_idx = i;
                best_child_phi = c_phi;
            } else if (c_delta < second_delta) {
                second_delta = c_delta;
            }
        }

        // In negamax df-pn:
        //   phi(n)   = min_c delta(c)
        //   delta(n) = sum_c phi(c)
        const uint32_t new_phi = min_delta;
        const uint32_t new_delta = sum_phi;

        if (th_phi <= new_phi || th_delta <= new_delta) {
            store(key, new_phi, new_delta, moves[best_idx].packed());
            return;
        }

        // Compute child thresholds for most-proving child `best_idx`
        uint32_t child_th_phi = sat_add(th_delta - new_delta, best_child_phi);
        uint32_t child_th_delta = std::min(th_phi, sat_add(second_delta, 1));

        b.make_move(moves[best_idx]);
        mid(b, attacker, child_th_phi, child_th_delta, ply + 1);
        b.unmake_move();
    }
}

void DfpnSolver::extract_pv(Board b, Color attacker, std::vector<Move>& pv, int max_len) const {
    pv.clear();
    for (int step = 0; step < max_len; ++step) {
        MoveList moves;
        generate_moves(b, moves);
        if (moves.empty()) break;

        uint32_t phi = 1, delta = 1;
        uint16_t best_pk = 0;
        lookup(b.hash(), phi, delta, best_pk);

        Move chosen = Move::null_move();
        if (best_pk != 0) {
            for (int i = 0; i < moves.count; ++i) {
                if (moves[i].packed() == best_pk) {
                    chosen = moves[i];
                    break;
                }
            }
        }
        // Fallback: pick child with smallest delta (or winning TB move)
        if (chosen.is_null()) {
            uint32_t best_d = INF_PN;
            for (int i = 0; i < moves.count; ++i) {
                b.make_move(moves[i]);
                uint32_t c_phi = 1, c_delta = 1;
                uint16_t dummy = 0;
                if (b.piece_count() <= tb::max_pieces()) {
                    tb::WDL w = tb::probe(b);
                    bool is_or_child = (b.side_to_move() == attacker);
                    bool att_win = (is_or_child && w == tb::WDL_WIN) || (!is_or_child && w == tb::WDL_LOSS);
                    c_delta = is_or_child ? (att_win ? INF_PN : 0) : (att_win ? 0 : INF_PN);
                } else {
                    lookup(b.hash(), c_phi, c_delta, dummy);
                }
                b.unmake_move();
                if (c_delta < best_d) {
                    best_d = c_delta;
                    chosen = moves[i];
                }
            }
        }

        if (chosen.is_null()) break;
        pv.push_back(chosen);
        b.make_move(chosen);
        if (b.is_draw(true, step + 1)) break;
    }
}

DfpnResult DfpnSolver::solve(Board& root, int time_limit_ms, uint64_t node_limit) {
    DfpnResult res;
    int64_t t0 = now_ms();
    nodes_ = 0;
    tbhits_ = 0;
    max_ply_ = 0;
    node_limit_ = node_limit;
    deadline_ms_ = (time_limit_ms > 0) ? (t0 + time_limit_ms) : 0;
    aborted_ = false;

    MoveList root_moves;
    generate_moves(root, root_moves);
    if (root_moves.empty()) {
        res.outcome = tb::WDL_LOSS;
        res.elapsed_ms = now_ms() - t0;
        return res;
    }

    // 0. Instant exact TB lookup at root
    if (root.piece_count() <= tb::max_pieces()) {
        tb::WDL w = tb::probe(root);
        if (w != tb::WDL_UNKNOWN) {
            res.outcome = w;
            res.tbhits = 1;
            res.nodes = 1;
            tb::WDL target = (w == tb::WDL_WIN) ? tb::WDL_LOSS :
                             (w == tb::WDL_DRAW) ? tb::WDL_DRAW : tb::WDL_WIN;
            for (int i = 0; i < root_moves.count; ++i) {
                root.make_move(root_moves[i]);
                tb::WDL cw = tb::probe(root);
                root.unmake_move();
                if (cw == target) {
                    res.best_move = root_moves[i];
                    res.pv = {root_moves[i]};
                    break;
                }
            }
            res.elapsed_ms = now_ms() - t0;
            return res;
        }
    }

    // Pass 1: Attempt to prove WIN for side-to-move (`root.side_to_move()`)
    const Color us = root.side_to_move();
    clear_tt();
    mid(root, us, INF_PN, INF_PN, 0);

    uint32_t phi1 = 1, delta1 = 1;
    uint16_t best1 = 0;
    lookup(root.hash(), phi1, delta1, best1);

    if (!aborted_ && phi1 == 0) {
        res.outcome = tb::WDL_WIN;
        res.phi = 0;
        res.delta = INF_PN;
        extract_pv(root, us, res.pv);
        if (!res.pv.empty()) res.best_move = res.pv[0];
        res.max_ply_reached = max_ply_;
        res.nodes = nodes_;
        res.tbhits = tbhits_;
        res.elapsed_ms = now_ms() - t0;
        return res;
    }

    bool us_disproved_win = (!aborted_ && delta1 == 0);

    // Pass 2: If side-to-move cannot force a WIN (or Pass 1 finished), test whether opponent can force a WIN
    if (us_disproved_win && !time_up()) {
        clear_tt();
        // Root is now an AND node for `~us`:
        //   phi == INF, delta == 0 -> `~us` wins (root LOSS)
        //   phi == 0, delta == INF -> `~us` cannot force a win -> PROVEN DRAW!
        mid(root, ~us, INF_PN, INF_PN, 0);

        uint32_t phi2 = 1, delta2 = 1;
        uint16_t best2 = 0;
        lookup(root.hash(), phi2, delta2, best2);

        if (!aborted_) {
            if (delta2 == 0) {
                res.outcome = tb::WDL_LOSS;
                res.phi = INF_PN;
                res.delta = 0;
                extract_pv(root, ~us, res.pv);
            } else if (phi2 == 0) {
                res.outcome = tb::WDL_DRAW;
                res.phi = 0;
                res.delta = 0;
                extract_pv(root, ~us, res.pv);
            }
            if (!res.pv.empty()) res.best_move = res.pv[0];
        }
    }

    if (res.best_move.is_null()) {
        res.best_move = root_moves[0];
        res.pv = {root_moves[0]};
    }
    res.phi = phi1;
    res.delta = delta1;
    res.max_ply_reached = max_ply_;
    res.nodes = nodes_;
    res.tbhits = tbhits_;
    res.elapsed_ms = now_ms() - t0;
    return res;
}

} // namespace checkers
