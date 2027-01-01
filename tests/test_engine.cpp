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

#include <atomic>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>

using namespace checkers;

namespace checkers {
// Narrow friend access for unit-testing horizon behavior without making
// qsearch or Worker part of the public engine API.
struct SearcherTestAccess {
    static bool null_move_pruning_enabled(const Searcher& search) {
        return search.null_move_pruning_mode_ != NullMovePruningMode::Off;
    }
    static NullMovePruningMode null_move_pruning_mode(const Searcher& search) {
        return search.null_move_pruning_mode_;
    }
    static NullMoveStats probe_nmp(Searcher& search, Board board, int depth,
                                   int alpha, int beta) {
        auto worker = std::make_unique<Searcher::Worker>();
        worker->acc_stack.reset_root(board);
        search.negamax(*worker, board, depth, alpha, beta, 0, false);
        NullMoveStats stats;
        stats.attempts = worker->nmp_attempts.load(std::memory_order_relaxed);
        stats.fail_highs = worker->nmp_fail_highs.load(std::memory_order_relaxed);
        stats.shallow_cutoffs = worker->nmp_shallow_cutoffs.load(std::memory_order_relaxed);
        stats.verification_attempts =
            worker->nmp_verification_attempts.load(std::memory_order_relaxed);
        stats.verification_passes =
            worker->nmp_verification_passes.load(std::memory_order_relaxed);
        stats.verification_rejects =
            worker->nmp_verification_rejects.load(std::memory_order_relaxed);
        return stats;
    }
    static int qsearch(Searcher& search, Board& board, int ply = 0) {
        auto worker = std::make_unique<Searcher::Worker>();
        worker->acc_stack.reset_root(board);
        return search.qsearch(*worker, board, -SCORE_INF, SCORE_INF, ply);
    }
    static bool reset_clears_learning(Searcher& search) {
        Searcher::Worker& w = *search.workers_[0];
        w.history[BLACK][1][2] = 123;
        w.cap_hist[WHITE][3][4] = -456;
        w.cont_hist[BLACK][MAN][5][KING][6] = 789;
        w.corr_hist[BLACK][17] = 321;
        w.king_corr_hist[WHITE][19] = -222;
        w.prev_corr_hist[BLACK][7][8] = 111;
        search.reset_for_new_game();
        return w.history[BLACK][1][2] == 0 &&
               w.cap_hist[WHITE][3][4] == 0 &&
               w.cont_hist[BLACK][MAN][5][KING][6] == 0 &&
               w.corr_hist[BLACK][17] == 0 &&
               w.king_corr_hist[WHITE][19] == 0 &&
               w.prev_corr_hist[BLACK][7][8] == 0;
    }
};
struct BoardTestAccess {
    static bool repetition_boundary_scan_is_correct() {
        Board board;
        const uint64_t current_hash = board.hash_;

        // Simulate a six-ply history with a matching candidate exactly at
        // the artificial null boundary (index 2). That candidate must be
        // ignored even when it falls inside the current search window.
        board.history_.clear();
        for (int i = 0; i < 6; ++i) {
            UndoState state{};
            state.hash = current_hash ^ 1ULL;
            board.history_.push_back(state);
        }
        board.history_[2].hash = current_hash;
        board.history_len_ = static_cast<int>(board.history_.size());
        board.quiet_plies_ = 6;
        board.repetition_floor_ = 2;

        const bool pre_boundary_ignored = !board.is_repetition(4);

        // A matching position strictly after the boundary must still be
        // detected as a twofold repetition within the current search.
        board.history_[4].hash = current_hash;
        const bool post_boundary_detected = board.is_repetition(2);
        return pre_boundary_ignored && post_boundary_detected;
    }

    static bool nested_null_restores_boundary() {
        Board board;
        if (board.repetition_floor_ != -1) return false;

        board.make_null_move();
        const int outer_floor = board.repetition_floor_;
        if (outer_floor != 1) return false;

        board.make_null_move();
        if (board.repetition_floor_ != 2) return false;

        board.unmake_null_move();
        if (board.repetition_floor_ != outer_floor) return false;

        board.unmake_null_move();
        return board.repetition_floor_ == -1;
    }

    static bool reset_clears_boundary() {
        Board board;
        board.make_null_move();
        if (board.repetition_floor_ < 0) return false;

        board.set_raw(BB_BLACK_START, BB_WHITE_START, 0, BLACK, 0);
        if (board.repetition_floor_ != -1) return false;

        board.make_null_move();
        if (board.repetition_floor_ < 0) return false;

        if (!board.set_fen("B:W21,22:B1,2")) return false;
        return board.repetition_floor_ == -1 && board.game_ply() == 0;
    }
};

} // namespace checkers

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (cond) {                                                           \
            ++g_passed;                                                       \
        } else {                                                              \
            ++g_failed;                                                       \
            std::cerr << "[FAIL] " << (msg) << " (" << __FILE__ << ":"        \
                      << __LINE__ << ")\n";                                   \
        }                                                                     \
    } while (0)

int main() {
    bb::init();
    zobrist::init();
    book::init();
    tb::init();

    // 0. Stable per-game self-play seeds and searcher reset
    {
        const uint64_t seed_a = training_rng::game_seed(1234567ULL, 42ULL);
        const uint64_t seed_b = training_rng::game_seed(1234567ULL, 43ULL);
        CHECK(seed_a == training_rng::game_seed(1234567ULL, 42ULL),
              "per-game seed is repeatable for the same master seed and index");
        CHECK(seed_a != seed_b, "different game indices receive distinct deterministic seeds");
        CHECK(seed_a != training_rng::game_seed(7654321ULL, 42ULL),
              "different master seeds produce different game seeds");

        Searcher searcher(4, 1);
        CHECK(SearcherTestAccess::reset_clears_learning(searcher),
              "new-game reset clears all learned search histories");

        Searcher nmp_searcher(4, 1);
        CHECK(SearcherTestAccess::null_move_pruning_mode(nmp_searcher) ==
                  NullMovePruningMode::Off,
              "null-move pruning is disabled by default");
        nmp_searcher.set_null_move_pruning(true);
        CHECK(SearcherTestAccess::null_move_pruning_mode(nmp_searcher) ==
                  NullMovePruningMode::Standard,
              "legacy null-move switch selects standard mode");
        nmp_searcher.set_null_move_pruning_mode(NullMovePruningMode::Conservative);
        CHECK(SearcherTestAccess::null_move_pruning_enabled(nmp_searcher) &&
                  SearcherTestAccess::null_move_pruning_mode(nmp_searcher) ==
                      NullMovePruningMode::Conservative,
              "conservative null-move mode can be selected explicitly");
        nmp_searcher.set_null_move_pruning(false);
        CHECK(!SearcherTestAccess::null_move_pruning_enabled(nmp_searcher),
              "legacy null-move switch disables every NMP mode");

        Board nmp_board;
        nmp_board.set_startpos();
        Searcher conservative_probe(4, 1);
        conservative_probe.set_null_move_pruning_mode(NullMovePruningMode::Conservative);
        const NullMoveStats conservative_stats =
            SearcherTestAccess::probe_nmp(conservative_probe, nmp_board, 7, -201, -200);
        CHECK(conservative_stats.attempts > 0,
              "conservative NMP attempts are instrumented on eligible middlegame nodes");
        CHECK(conservative_stats.verification_attempts == conservative_stats.fail_highs,
              "conservative NMP verifies every null-search fail-high");
        CHECK(conservative_stats.shallow_cutoffs == 0,
              "conservative NMP never accepts an unverified shallow cutoff");

        Searcher standard_probe(4, 1);
        standard_probe.set_null_move_pruning_mode(NullMovePruningMode::Standard);
        const NullMoveStats standard_stats =
            SearcherTestAccess::probe_nmp(standard_probe, nmp_board, 7, -201, -200);
        CHECK(standard_stats.shallow_cutoffs == standard_stats.fail_highs,
              "standard shallow NMP fail-highs retain the legacy shortcut");
        CHECK(standard_stats.verification_attempts == 0,
              "standard shallow NMP does not run high-depth verification");
    }

    // 1. Perft exactness (OEIS A005163 / English Draughts)
    {
        Board b;
        CHECK(perft(b, 1) == 7ULL,       "perft(1) == 7");
        CHECK(perft(b, 2) == 49ULL,      "perft(2) == 49");
        CHECK(perft(b, 3) == 302ULL,     "perft(3) == 302");
        CHECK(perft(b, 4) == 1469ULL,    "perft(4) == 1469");
        CHECK(perft(b, 5) == 7361ULL,    "perft(5) == 7361");
        CHECK(perft(b, 6) == 36768ULL,   "perft(6) == 36768");
        CHECK(perft(b, 7) == 179740ULL,  "perft(7) == 179740");
        CHECK(perft(b, 8) == 845931ULL,  "perft(8) == 845931");
    }

    // 2. 180-degree color-flip symmetry
    {
        for (int s = 0; s < 32; ++s) {
            Bitboard b1 = sq_bb(static_cast<Square>(s));
            CHECK(flip_bb(b1) == sq_bb(flip_sq(static_cast<Square>(s))), "flip_bb matches flip_sq");
        }
        CHECK(flip_bb(BB_BLACK_START) == BB_WHITE_START, "flip_bb(BLACK_START) == WHITE_START");
    }

    // 3. Mandatory capture & multi-jump rules
    {
        Board b;
        // Black man on 10, White men on 14 and 22 -> must double-jump 10x17x26
        CHECK(b.set_fen("B:W14,22:B10"), "parse double-jump FEN");
        MoveList list;
        generate_moves(b, list);
        CHECK(list.count == 1, "exactly 1 forced double-jump");
        CHECK(list[0].is_capture(), "move is capture");
        CHECK(list[0].path_len == 2, "double-jump has 2 hops");
        CHECK(list[0].to_pdn() == "10x17x26", "PDN is 10x17x26");
        CHECK(popcount(list[0].captured) == 2, "2 pieces captured");
    }

    // 4. Crowning immediately ends turn (WCDF rule)
    {
        Board b;
        // Black man on 22, White men on 26 and 27 -> jumps 22x31 and promotes;
        // must NOT continue jumping backward over 27 to 24!
        CHECK(b.set_fen("B:W26,27:B22"), "parse crowning-stops-jump FEN");
        MoveList list;
        generate_moves(b, list);
        CHECK(list.count == 1, "crowning stops multi-jump");
        CHECK(list[0].is_promo(), "move is promotion");
        CHECK(list[0].path_len == 1, "single hop onto king row");
        CHECK(list[0].to_pdn() == "22x31", "PDN is 22x31");
    }

    // 5. King 4-jump diamond returning to starting square
    {
        Board b;
        // Black king on 10, White men on 14, 15, 22, 23 (actually 14, 22, 23, 15 -> 10x17x26x19x10)
        // Let's verify squares: 10(r2,c3) -> over 14(r3,c2) to 17(r4,c1) -> over 22(r5,c2) to 26(r6,c3)
        // -> over 23(r5,c4) to 19(r4,c5) -> over 15(r3,c4) back to 10(r2,c3)!
        CHECK(b.set_fen("B:W14,15,22,23:BK10"), "parse king diamond FEN");
        MoveList list;
        generate_moves(b, list);
        CHECK(list.count == 2, "2 four-jump diamond loops (CW and CCW)");
        CHECK(list[0].path_len == 4 && list[0].to == 9, "king returns to sq 10 after 4 jumps");
    }

    // 6. Incremental Zobrist hash parity over make/unmake
    {
        Board b;
        b.set_startpos();
        MoveList list;
        generate_moves(b, list);
        bool hash_ok = true;
        for (int i = 0; i < list.count; ++i) {
            uint64_t h0 = b.hash();
            b.make_move(list[i]);
            uint64_t h_inc = b.hash();
            b.recompute_hashes();
            if (h_inc != b.hash()) hash_ok = false;
            b.unmake_move();
            if (b.hash() != h0) hash_ok = false;
        }
        CHECK(hash_ok, "incremental Zobrist hash exact parity");
    }

    // 7. FEN roundtrip
    {
        Board b;
        std::string fen = "W:WK1,14,22:B5,K19,27";
        CHECK(b.set_fen(fen), "set_fen succeeds");
        CHECK(b.to_fen() == fen, "FEN roundtrip exact match");
    }

    // 7a. Quiet-horizon terminal detection (blocked side to move loses)
    {
        Board blocked;
        CHECK(blocked.set_fen("B:W1,2,3,29,30:B25"), "parse blocked qsearch position");
        CHECK(!has_captures(blocked), "blocked qsearch position has no captures");
        CHECK(!has_quiet_moves(blocked), "blocked qsearch position has no quiet moves");
        MoveList legal;
        generate_moves(blocked, legal);
        CHECK(legal.empty(), "blocked qsearch position has no legal moves");

        Searcher searcher(4, 1);
        const int terminal = SearcherTestAccess::qsearch(searcher, blocked, 7);
        CHECK(terminal == -SCORE_WIN + 7, "qsearch scores an immobilized side as a loss");

        Board mobile;
        CHECK(mobile.set_fen("B:W1,2,3,29:B25"), "parse mobile qsearch position");
        CHECK(has_quiet_moves(mobile), "mobile qsearch position has a quiet move");
        const int ordinary = SearcherTestAccess::qsearch(searcher, mobile, 7);
        CHECK(ordinary > -SCORE_WIN_IN_MAX && ordinary < SCORE_WIN_IN_MAX,
              "qsearch does not score a mobile quiet position as terminal");
    }

    // 7b. Undo history grows beyond its initial reserve.
    {
        Board b;
        const std::string start_fen = b.to_fen();
        const uint64_t start_hash = b.hash();
        const Color start_side = b.side_to_move();
        constexpr int plies = Board::MAX_HISTORY + MAX_PLY + 1;

        for (int i = 0; i < plies; ++i) b.make_null_move();
        CHECK(b.game_ply() == plies, "undo history grows beyond its initial reserve");
        for (int i = 0; i < plies; ++i) b.unmake_null_move();

        CHECK(b.game_ply() == 0, "all extended-history undo frames are popped");
        CHECK(b.to_fen() == start_fen, "extended-history unmake restores the complete board");
        CHECK(b.hash() == start_hash && b.side_to_move() == start_side,
              "extended-history unmake restores hash and side to move");
    }


    // Repetition history must not cross an artificial null-move boundary.
    {
        const char* cycle[] = {"1-5", "2-6", "5-1", "6-2"};
        Board legal;
        CHECK(legal.set_fen("B:WK2:BK1"),
              "parse minimal legal repetition position");

        int made = 0;
        for (const char* pdn : cycle) {
            Move move;
            if (!legal.parse_move(pdn, move)) {
                CHECK(false, "minimal ordinary repetition cycle is legal");
                break;
            }
            legal.make_move(move);
            ++made;
        }
        CHECK(made == 4, "minimal ordinary repetition cycle completed");
        if (made == 4) {
            CHECK(!legal.is_repetition(0),
                  "two occurrences are not yet a game threefold draw");
            CHECK(legal.is_repetition(4),
                  "ordinary search twofold repetition is detected");

            int second_cycle = 0;
            for (const char* pdn : cycle) {
                Move move;
                if (!legal.parse_move(pdn, move)) {
                    CHECK(false, "second minimal repetition cycle is legal");
                    break;
                }
                legal.make_move(move);
                ++second_cycle;
            }
            CHECK(second_cycle == 4, "second minimal repetition cycle completed");
            if (second_cycle == 4) {
                CHECK(legal.is_repetition(0),
                      "ordinary game threefold repetition remains detected");
            }
        }

        CHECK(BoardTestAccess::repetition_boundary_scan_is_correct(),
              "pre-null repetition candidate is ignored while post-null candidate is detected");
        CHECK(BoardTestAccess::nested_null_restores_boundary(),
              "nested null moves restore the repetition boundary index");
        CHECK(BoardTestAccess::reset_clears_boundary(),
              "set_raw and set_fen clear the artificial repetition boundary");
    }

    // 8. Exact Retrograde Tablebase verification
    {
        CHECK(tb::max_pieces() >= 3, "at least 3-piece TB loaded");

        // 1K vs 1K in center is a theoretical DRAW
        Board b;
        b.set_fen("B:WK19:BK14");
        CHECK(tb::probe(b) == tb::WDL_DRAW, "1K vs 1K center is exact TB DRAW");

        // 1K vs 1K where Black immediately jumps White's king -> WIN
        b.set_fen("B:WK14:BK10");
        CHECK(tb::probe(b) == tb::WDL_WIN, "1K vs 1K immediate capture is exact TB WIN");

        // 2K vs 1K (Black 2K on 14, 15 vs White 1K on 1) -> WIN
        b.set_fen("B:WK1:BK14,K15");
        CHECK(tb::probe(b) == tb::WDL_WIN, "2K vs 1K is exact TB WIN");

        // Symmetric: White to move with 1K vs 2K -> LOSS
        b.set_fen("W:WK1:BK14,K15");
        CHECK(tb::probe(b) == tb::WDL_LOSS, "1K vs 2K (White to move) is exact TB LOSS");

        if (tb::max_pieces() >= 4) {
            // 3K vs 1K -> WIN
            b.set_fen("B:WK4:BK14,K15,K18");
            CHECK(tb::probe(b) == tb::WDL_WIN, "3K vs 1K is exact TB WIN (4-piece)");
        }
    }

    // 9. Opening book probe & opening name detection
    {
        Board b;
        b.set_startpos();
        Move bm;
        CHECK(book::probe(b, bm), "opening book probes startpos");
        Move m1, m2;
        CHECK(b.parse_move("11-15", m1), "parse 11-15");
        b.make_move(m1);
        CHECK(b.parse_move("22-18", m2), "parse 22-18");
        b.make_move(m2);
        CHECK(book::opening_name(b) == "Single Corner", "detects Single Corner opening");
    }

    // 10. Search, Multi-PV, Lazy SMP & Exact Solver
    {
        Searcher s(8, 2);
        Board b;
        b.set_startpos();
        book::set_enabled(false);

        SearchLimits lim;
        lim.max_depth = 8;
        lim.silent = true;
        SearchResult r = s.search(b, lim);
        CHECK(!r.best_move.is_null(), "Lazy SMP 2-thread search returns valid move");
        CHECK(r.depth == 8, "search reached depth 8");
        CHECK(r.nodes > 100, "search visited nodes");

        // Node limits cover aggregate Lazy SMP work, not just the primary
        // search worker. The tolerance accounts for periodic stop polling.
        {
            constexpr uint64_t node_budget = 20000;
            constexpr int worker_count = 2;
            Searcher limited(8, worker_count);
            SearchLimits node_limits;
            node_limits.max_depth = 48;
            node_limits.max_nodes = node_budget;
            node_limits.silent = true;

            const SearchResult limited_result =
                limited.search(b, node_limits);

            uint64_t poll_stride =
                node_budget / (static_cast<uint64_t>(worker_count) * 32);
            if (poll_stride < 1) poll_stride = 1;
            if (poll_stride > 64) poll_stride = 64;
            const uint64_t tolerance =
                static_cast<uint64_t>(worker_count) *
                    (poll_stride + 4) + 32;

            CHECK(limited_result.nodes >= node_budget,
                  "Lazy SMP node-limited search reaches its aggregate budget");
            CHECK(limited_result.nodes <= node_budget + tolerance,
                  "Lazy SMP node-limited search stays close to its aggregate budget");
        }

        // Multi-PV
        s.set_threads(1);
        s.set_multipv(3);
        SearchResult mpv = s.search(b, lim);
        CHECK(mpv.multipv.size() == 3, "Multi-PV returns 3 distinct lines");

        // Exact df-pn solver on a 4-piece TB endgame
        s.set_multipv(1);
        Board endg;
        endg.set_fen("B:WK1:BK14,K15");
        SolverResult sr = s.solve(endg, 20, 2000);
        CHECK(sr.outcome == tb::WDL_WIN, "df-pn solver proves 2K vs 1K WIN");
        CHECK(!sr.best_move.is_null(), "df-pn solver returns winning move");

        // Exact df-pn solver on a 5-piece position (beyond 4pc TB horizon -> proves via search into 4pc TB!)
        Board endg5;
        endg5.set_fen("B:WK1,22:BK14,K15,K18"); // Black has 3K vs 1K+1M -> overwhelming forced win into 4pc TB
        SolverResult sr5 = s.solve(endg5, 24, 3000);
        CHECK(sr5.outcome == tb::WDL_WIN, "df-pn solver proves 5-piece 3K vs 1K1M WIN");
        CHECK(!sr5.best_move.is_null(), "df-pn 5-piece solver returns winning move");
        CHECK(sr5.tbhits > 0, "df-pn 5-piece solver anchored by retrograde TB hits");

        // Expanded opening book coverage
        CHECK(book::position_count() >= 150, "expanded 3-move ballot book has >=150 positions");

        // Bit-exact incremental lazy NNUE AccumulatorStack parity (quiet, capture, promotion)
        if (nnue::load_network("networks/aegis-ck-v2.nnue", true) ||
            nnue::load_network("networks/aegis-ck-v1.nnue", true)) {
            Board nb;
            nb.set_fen("B:W18,22,26,K30:B14,K19,21");
            nnue::AccumulatorStack st;
            st.reset_root(nb);
            CHECK(st.evaluate(0, nb) == nnue::evaluate(nb), "lazy NNUE root matches full eval");

            bool exact_ok = true;
            MoveList m1;
            generate_moves(nb, m1);
            for (int i = 0; i < m1.count; ++i) {
                st.push_move(0, nb, m1[i]);
                nb.make_move(m1[i]);
                MoveList m2;
                generate_moves(nb, m2);
                for (int j = 0; j < m2.count; ++j) {
                    st.push_move(1, nb, m2[j]);
                    nb.make_move(m2[j]);
                    if (st.evaluate(2, nb) != nnue::evaluate(nb)) {
                        exact_ok = false;
                    }
                    nb.unmake_move();
                }
                nb.unmake_move();
            }
            CHECK(exact_ok, "lazy incremental NNUE matches full refresh bit-for-bit across 2-ply sequences");
        }
    }

    // 11. Regression: deep king-endgame search must fit a fresh OS thread stack.
    {
        std::atomic<bool> search_completed{false};
        std::thread endgame_search([&search_completed]() {
            Board endgame;
            if (!endgame.set_fen("W:WK2,K5,6:B3,8,10,12,K14,K18,20:H3")) {
                return;
            }

            Searcher searcher(8, 1);
            SearchLimits limits;
            limits.movetime_ms = 200;
            limits.silent = true;
            const SearchResult result = searcher.search(endgame, limits);
            search_completed.store(!result.best_move.is_null(), std::memory_order_relaxed);
        });
        endgame_search.join();
        CHECK(search_completed.load(std::memory_order_relaxed),
              "deep king-endgame search completes on a fresh worker thread stack");
    }

    std::cout << "AegisCheckers Test Suite: " << g_passed << " passed, " << g_failed << " failed.\n";
    return g_failed == 0 ? 0 : 1;
}
