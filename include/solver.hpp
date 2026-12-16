#pragma once

#include "board.hpp"
#include "tb.hpp"
#include "types.hpp"

#include <cstdint>
#include <vector>

namespace checkers {

struct DfpnResult {
    tb::WDL outcome = tb::WDL_UNKNOWN;
    Move best_move = Move::null_move();
    uint32_t phi = 0;
    uint32_t delta = 0;
    int max_ply_reached = 0;
    uint64_t nodes = 0;
    uint64_t tbhits = 0;
    int64_t elapsed_ms = 0;
    std::vector<Move> pv;
};

// Depth-First Proof-Number Search (df-pn, Nagai 2002) Exact Endgame & Tactical Solver
// Anchored by the exact retrograde endgame tablebase (2..6 pieces).
class DfpnSolver {
public:
    explicit DfpnSolver(size_t tt_entries = (1u << 19)); // 512K entries (~12 MB)

    // Attempt to mathematically prove WIN, LOSS, or DRAW for side-to-move in `root`.
    // Uses dual df-pn proof passes (prove side-to-move WIN, then prove opponent WIN).
    DfpnResult solve(Board& root, int time_limit_ms = 5000, uint64_t node_limit = 5000000);

private:
    static constexpr uint32_t INF_PN = 1000000000u;

    struct PnEntry {
        uint64_t key = 0;
        uint32_t phi = 1;
        uint32_t delta = 1;
        uint16_t best_move = 0;
        uint8_t generation = 0;
    };

    void clear_tt();
    void lookup(uint64_t key, uint32_t& phi, uint32_t& delta, uint16_t& best_mv) const;
    void store(uint64_t key, uint32_t phi, uint32_t delta, uint16_t best_mv);

    // Core df-pn MID routine proving whether `attacker` can force a WIN from `b`.
    void mid(Board& b, Color attacker, uint32_t th_phi, uint32_t th_delta, int ply);

    // Evaluate terminal / TB leaf for `attacker` winning
    bool eval_leaf(const Board& b, Color attacker, int ply, uint32_t& phi, uint32_t& delta);

    void extract_pv(Board b, Color attacker, std::vector<Move>& pv, int max_len = 24) const;

    bool time_up() const;

    std::vector<PnEntry> tt_;
    size_t mask_ = 0;
    uint8_t gen_ = 0;

    uint64_t nodes_ = 0;
    uint64_t tbhits_ = 0;
    int max_ply_ = 0;
    uint64_t node_limit_ = 0;
    int64_t deadline_ms_ = 0;
    bool aborted_ = false;
};

} // namespace checkers
