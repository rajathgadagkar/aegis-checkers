#pragma once

#include "board.hpp"
#include "nnue.hpp"
#include "tb.hpp"
#include "tt.hpp"
#include "types.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace checkers {

struct SearchLimits {
    int max_depth = 64;
    int movetime_ms = 0;
    uint64_t max_nodes = 0;
    int btime_ms = 0;
    int wtime_ms = 0;
    int binc_ms = 0;
    int winc_ms = 0;
    bool infinite = false;
    bool silent = false;
};

struct PVLine {
    int score = 0;
    int depth = 0;
    int seldepth = 0;
    std::vector<Move> moves;
};

struct SearchResult {
    Move best_move = Move::null_move();
    int score = 0;
    int depth = 0;
    int seldepth = 0;
    uint64_t nodes = 0;
    uint64_t tbhits = 0;
    int64_t elapsed_ms = 0;
    std::vector<Move> pv;
    std::vector<PVLine> multipv;
    tb::WDL root_tb = tb::WDL_UNKNOWN;
};

struct SolverResult {
    tb::WDL outcome = tb::WDL_UNKNOWN;
    Move best_move = Move::null_move();
    int depth = 0;
    uint64_t nodes = 0;
    uint64_t tbhits = 0;
    int64_t elapsed_ms = 0;
    std::vector<Move> pv;
};

using InfoCallback = std::function<void(const std::string&)>;

class Searcher {
public:
    explicit Searcher(size_t tt_mb = 32, int threads = 1);
    ~Searcher();

    void set_tt_size(size_t mb);
    void set_threads(int threads);
    void set_multipv(int n);
    void set_rule40(bool enabled);
    void set_null_move_pruning(bool enabled);
    void set_verify_all_null_move_pruning(bool enabled);
    void set_nmp_diagnostics_enabled(bool enabled);
    void set_move_overhead(int ms);
    void set_info_callback(InfoCallback cb);
    void clear_tt();
    // Reset TT and all learned worker heuristics between independent training games.
    // Call only while no search is active.
    void reset_for_new_game();
    void stop();

    SearchResult search(Board& root, const SearchLimits& limits);

    // Exact WDL Proof Solver anchored by retrograde tablebases
    SolverResult solve(Board& root, int max_depth = 40, int movetime_ms = 10000);

private:
    friend struct SearcherTestAccess;

    // Negamax also recurses at the same search ply for verification searches.
    // Keep large per-node scratch buffers in the heap-backed Worker, indexed by
    // recursion depth rather than search ply.
    static constexpr int MAX_SEARCH_FRAMES = 2 * MAX_PLY + 8;

    enum NMPEvent : std::size_t {
        NMP_ATTEMPTS = 0,
        NMP_FAIL_HIGHS,
        NMP_CUTOFFS,
        NMP_VERIFICATION_SEARCHES,
        NMP_VERIFICATION_PASSES,
        NMP_VERIFICATION_REJECTS,
        NMP_EVENT_COUNT
    };

    static constexpr std::size_t NMP_BUCKET_COUNT = 5;

    struct NMPBucket {
        std::array<std::atomic<uint64_t>, NMP_EVENT_COUNT> counts{};

        NMPBucket() {
            reset();
        }

        void reset() {
            for (auto& count : counts) {
                count.store(0, std::memory_order_relaxed);
            }
        }
    };

    struct NMPStats {
        NMPBucket total{};
        std::array<NMPBucket, NMP_BUCKET_COUNT> by_depth{};
        std::array<NMPBucket, NMP_BUCKET_COUNT> by_piece_count{};

        static std::size_t depth_bucket(int depth) {
            if (depth <= 6) return 0;
            if (depth <= 9) return 1;
            if (depth <= 13) return 2;
            if (depth <= 19) return 3;
            return 4;
        }

        static std::size_t material_bucket(int pieces) {
            if (pieces <= 8) return 0;
            if (pieces <= 12) return 1;
            if (pieces <= 16) return 2;
            if (pieces <= 20) return 3;
            return 4;
        }

        void reset() {
            total.reset();
            for (auto& bucket : by_depth) bucket.reset();
            for (auto& bucket : by_piece_count) bucket.reset();
        }

        void record(NMPEvent event, int depth, int pieces) {
            const auto index = static_cast<std::size_t>(event);

            total.counts[index].fetch_add(
                1, std::memory_order_relaxed
            );
            by_depth[depth_bucket(depth)].counts[index].fetch_add(
                1, std::memory_order_relaxed
            );
            by_piece_count[material_bucket(pieces)].counts[index].fetch_add(
                1, std::memory_order_relaxed
            );
        }
    };

    struct Worker {
        struct SearchFrame {
            MoveList moves{};
            int scores[MAX_MOVES]{};
            Move quiets_tried[MAX_MOVES]{};
            PieceType quiets_pt[MAX_MOVES]{};
            int quiets_count = 0;
            Move caps_tried[MAX_MOVES]{};
            int caps_count = 0;
        };

        int id = 0;
        std::atomic<uint64_t> nodes{0};
        std::atomic<uint64_t> tbhits{0};
        NMPStats nmp_stats{};
        int seldepth = 0;

        Move killers[MAX_PLY][2]{};
        Move countermoves[32][32]{};
        int16_t history[COLOR_NB][32][32]{};
        int16_t pt_history[COLOR_NB][PIECE_TYPE_NB][32]{};
        int16_t cap_hist[COLOR_NB][32][32]{};
        int16_t cont_hist[COLOR_NB][PIECE_TYPE_NB][32][PIECE_TYPE_NB][32]{};
        int16_t corr_hist[COLOR_NB][4096]{};
        int16_t king_corr_hist[COLOR_NB][4096]{};
        int16_t prev_corr_hist[COLOR_NB][32][32]{};
        Move pv_table[MAX_PLY][MAX_PLY]{};
        int pv_len[MAX_PLY]{};
        int static_eval_stack[MAX_PLY]{};
        Move move_stack[MAX_PLY]{};
        PieceType pt_stack[MAX_PLY]{};
        uint64_t root_nodes[32][32]{};
        bool root_tb_fighting = false;
        nnue::AccumulatorStack acc_stack;

        // Reusable recursion scratch: these large arrays used to live in each
        // recursive call frame and could exhaust small std::thread stacks.
        SearchFrame search_frames[MAX_SEARCH_FRAMES]{};
        MoveList qsearch_moves[MAX_PLY]{};

        // Per-worker root result for Lazy SMP voting
        Move best_move = Move::null_move();
        int best_score = 0;
        int completed_depth = 0;
        std::vector<Move> best_pv;
    };

    inline int eval_pos(Worker& w, const Board& b, int ply);
    int negamax(Worker& w, Board& b, int depth, int alpha, int beta, int ply, bool cut_node,
                bool allow_null = true,
                const std::vector<Move>* excluded_root_moves = nullptr,
                Move excluded_move = Move::null_move(),
                int stack_depth = 0);
    int qsearch(Worker& w, Board& b, int alpha, int beta, int ply);

    void check_time(Worker& w);
    bool should_stop() const;
    void emit_info(const std::string& line) const;
    void worker_loop(int worker_idx);

    TranspositionTable tt_;
    int num_threads_ = 1;
    int multipv_ = 1;
    bool rule40_ = true;
    bool use_null_move_pruning_ = false;
    bool verify_all_null_move_pruning_ = false;
    bool nmp_diagnostics_enabled_ = false;
    int move_overhead_ms_ = 25;
    InfoCallback info_cb_;

    std::atomic<bool> stop_flag_{false};
    std::chrono::steady_clock::time_point start_time_;
    int64_t soft_limit_ms_ = 0;
    int64_t hard_limit_ms_ = 0;
    uint64_t node_limit_ = 0;

    // Persistent Lazy SMP helper thread pool
    std::vector<std::unique_ptr<Worker>> workers_;
    std::vector<std::thread> helper_threads_;
    std::mutex pool_mtx_;
    std::condition_variable pool_cv_;
    std::condition_variable done_cv_;
    bool pool_exit_ = false;
    uint64_t search_epoch_ = 0;
    int active_helpers_ = 0;
    Board helper_root_;
    int helper_max_depth_ = 64;
};

} // namespace checkers
