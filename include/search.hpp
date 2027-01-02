#pragma once

#include "board.hpp"
#include "nnue.hpp"
#include "tb.hpp"
#include "tt.hpp"
#include "types.hpp"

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

enum class LMRMode : uint8_t { Standard, Aggressive };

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

struct SearchStats {
    uint64_t negamax_nodes = 0;
    uint64_t qsearch_nodes = 0;
    uint64_t tt_probes = 0;
    uint64_t tt_hits = 0;
    uint64_t tt_cutoffs = 0;
    uint64_t q_tt_probes = 0;
    uint64_t q_tt_hits = 0;
    uint64_t q_tt_cutoffs = 0;
    uint64_t move_nodes = 0;
    uint64_t generated_moves = 0;
    uint64_t searched_moves = 0;
    uint64_t beta_cutoffs = 0;
    uint64_t first_move_cutoffs = 0;
    uint64_t cutoff_index_sum = 0;
    uint64_t cutoffs_2_3 = 0;
    uint64_t cutoffs_4_7 = 0;
    uint64_t cutoffs_8_plus = 0;
    uint64_t quiet_beta_cutoffs = 0;
    uint64_t tactical_beta_cutoffs = 0;
    uint64_t tt_move_first = 0;
    uint64_t tt_move_searched = 0;
    uint64_t tt_move_cutoffs = 0;
    uint64_t lmr_attempts = 0;
    uint64_t lmr_researches = 0;
    uint64_t lmr_aggressive_increments = 0;
    uint64_t lmr_research_confirmed = 0;
    uint64_t lmr_research_refuted = 0;
    uint64_t lmr_deeper_researches = 0;
    uint64_t lmr_shallower_researches = 0;
    uint64_t lmp_prunes = 0;
    uint64_t futility_prunes = 0;
    uint64_t lmr_history_prunes = 0;
    uint64_t lmr_futility_prunes = 0;
    uint64_t qsearch_move_nodes = 0;
    uint64_t qsearch_generated_moves = 0;
    uint64_t qsearch_searched_moves = 0;
    uint64_t qsearch_beta_cutoffs = 0;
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
    SearchStats search_stats;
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
    void set_lmr_mode(LMRMode mode);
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
        SearchStats search_stats;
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
    // Null-move pruning is opt-in: artificial pass moves can be unreliable in draughts.
    bool use_null_move_pruning_ = false;
    LMRMode lmr_mode_ = LMRMode::Standard;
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
