#include "uci.hpp"
#include "bitboard.hpp"
#include "book.hpp"
#include "eval.hpp"
#include "movegen.hpp"
#include "nnue.hpp"
#include "tb.hpp"
#include "zobrist.hpp"

#include <chrono>
#include <iostream>
#include <sstream>
#include <vector>

namespace checkers {

UCIEngine::UCIEngine() : searcher_(32, 1) {
    bb::init();
    zobrist::init();
    book::init();
    tb::init();

    // Auto-load default NNUE network if present (v5 preferred, v4/v3/v2/v1 fallback)
    const char* default_nets[] = {
        "networks/aegis-ck-v5.nnue",
        "/aegis-ck-v5.nnue",
        "networks/aegis-ck-v4.nnue",
        "/aegis-ck-v4.nnue",
        "networks/aegis-ck-v3.nnue",
        "/aegis-ck-v3.nnue",
        "networks/aegis-ck-v2.nnue",
        "/aegis-ck-v2.nnue",
        "networks/aegis-ck-v1.nnue",
        "/aegis-ck-v1.nnue"
    };
    for (const char* p : default_nets) {
        if (nnue::load_network(p, true)) {
            nnue::set_enabled(true);
            break;
        }
    }

    searcher_.set_info_callback([this](const std::string& line) {
        println(line);
    });
}

UCIEngine::~UCIEngine() {
    stop_search_thread();
}

void UCIEngine::println(const std::string& s) {
    std::lock_guard<std::mutex> lk(io_mtx_);
    std::cout << s << "\n" << std::flush;
}

void UCIEngine::stop_search_thread() {
    searcher_.stop();
    if (search_thread_.joinable()) {
        search_thread_.join();
    }
}

void UCIEngine::loop() {
    std::string line;
    while (!quit_ && std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        handle_command(line);
    }
    stop_search_thread();
}

void UCIEngine::handle_command(const std::string& line) {
    std::istringstream iss(line);
    std::string cmd;
    if (!(iss >> cmd)) return;

    std::string rest;
    std::getline(iss, rest);
    if (!rest.empty() && rest[0] == ' ') rest.erase(0, 1);

    if (cmd == "uci" || cmd == "about") {
        println(std::string("id name ") + ENGINE_NAME + " " + ENGINE_VERSION);
        println(std::string("id author ") + ENGINE_AUTHOR);
        println("option name Hash type spin default 32 min 1 max 1024");
        println("option name Threads type spin default 1 min 1 max 64");
        println("option name MultiPV type spin default 1 min 1 max 64");
        println("option name UseNNUE type check default true");
        println("option name UseNullMovePruning type check default false");
        println("option name LMRMode type combo default Standard var Standard var Aggressive");
        println("option name EvalFile type string default networks/aegis-ck-v5.nnue");
        println("option name OwnBook type check default true");
        println("option name BookBestMove type check default false");
        println("option name TBFile type string default tablebases/aegis-4pc.tb");
        println("option name FortyMoveRule type check default true");
        println("option name MoveOverhead type spin default 25 min 0 max 5000");
        println("info string Tablebase loaded: up to " + std::to_string(tb::max_pieces()) + "-piece exact WDL");
        if (nnue::is_loaded()) {
            println("info string NNUE loaded: " + nnue::loaded_path());
        } else {
            println("info string NNUE not found; using tapered HCE");
        }
        println("uciok");
    } else if (cmd == "isready") {
        println("readyok");
    } else if (cmd == "ucinewgame") {
        stop_search_thread();
        searcher_.clear_tt();
        board_.set_startpos();
    } else if (cmd == "position") {
        stop_search_thread();
        handle_position(rest);
    } else if (cmd == "setoption") {
        stop_search_thread();
        handle_setoption(rest);
    } else if (cmd == "go") {
        stop_search_thread();
        handle_go(rest);
    } else if (cmd == "stop") {
        stop_search_thread();
    } else if (cmd == "quit") {
        stop_search_thread();
        quit_ = true;
    } else if (cmd == "fen") {
        stop_search_thread();
        println("fen " + board_.to_fen());
    } else if (cmd == "validate") {
        stop_search_thread();
        println("validation " + std::to_string(last_position_applied_) + " " +
                std::to_string(last_position_expected_));
    } else if (cmd == "legalmoves") {
        stop_search_thread();
        MoveList legal_moves;
        generate_moves(board_, legal_moves);
        std::string response = "legalmoves";
        for (const Move& move : legal_moves) {
            response += " " + move.to_pdn();
        }
        println(response);
    } else if (cmd == "d") {
        println(board_.to_ascii());
        println("Static eval (HCE): " + std::to_string(eval::evaluate_hce(board_)) + " cp");
        if (nnue::is_loaded()) {
            println("Static eval (NNUE): " + std::to_string(nnue::evaluate(board_)) + " cp");
        }
        std::string op = book::opening_name(board_);
        if (!op.empty()) println("Opening: " + op);
        if (board_.piece_count() <= tb::max_pieces()) {
            tb::WDL w = tb::probe(board_);
            const char* ws = (w == tb::WDL_WIN) ? "WIN" : (w == tb::WDL_DRAW) ? "DRAW" : (w == tb::WDL_LOSS) ? "LOSS" : "UNKNOWN";
            println(std::string("Exact TB WDL: ") + ws);
        }
    } else if (cmd == "tbprobe") {
        tb::WDL w = tb::probe(board_);
        const char* ws = (w == tb::WDL_WIN) ? "WIN" : (w == tb::WDL_DRAW) ? "DRAW" : (w == tb::WDL_LOSS) ? "LOSS" : "UNKNOWN";
        println(std::string("tb ") + ws);
    } else if (cmd == "solve") {
        stop_search_thread();
        handle_solve(rest);
    } else if (cmd == "bench") {
        stop_search_thread();
        int d = 12;
        if (!rest.empty()) {
            try { d = std::stoi(rest); } catch (...) {}
        }
        run_bench(d);
    } else if (cmd == "perft") {
        stop_search_thread();
        int d = 6;
        if (!rest.empty()) {
            try { d = std::stoi(rest); } catch (...) {}
        }
        auto t0 = std::chrono::steady_clock::now();
        uint64_t n = perft(board_, d);
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        println("perft(" + std::to_string(d) + ") = " + std::to_string(n) +
                " (" + std::to_string(ms) + " ms)");
    }
}

void UCIEngine::handle_position(const std::string& args) {
    std::istringstream iss(args);
    std::string tok;
    last_position_applied_ = 0;
    last_position_expected_ = 0;
    if (!(iss >> tok)) return;

    if (tok == "startpos") {
        board_.set_startpos();
        iss >> tok; // optional "moves"
    } else if (tok == "fen") {
        std::string fen;
        while (iss >> tok) {
            if (tok == "moves") break;
            if (!fen.empty()) fen += ' ';
            fen += tok;
        }
        if (!board_.set_fen(fen)) {
            last_position_expected_ = 1;
            return;
        }
    } else {
        return;
    }

    if (tok == "moves") {
        Move move;
        while (iss >> tok) {
            ++last_position_expected_;
            if (!board_.parse_move(tok, move)) break;
            board_.make_move(move);
            ++last_position_applied_;
        }
    }
}

void UCIEngine::handle_setoption(const std::string& args) {
    std::istringstream iss(args);
    std::string tok, name, value;
    bool reading_name = false, reading_val = false;
    while (iss >> tok) {
        if (tok == "name") { reading_name = true; reading_val = false; continue; }
        if (tok == "value") { reading_name = false; reading_val = true; continue; }
        if (reading_name) {
            if (!name.empty()) name += ' ';
            name += tok;
        } else if (reading_val) {
            if (!value.empty()) value += ' ';
            value += tok;
        }
    }

    if (name == "Hash") {
        try { searcher_.set_tt_size(static_cast<size_t>(std::stoi(value))); } catch (...) {}
    } else if (name == "Threads") {
        try { searcher_.set_threads(std::stoi(value)); } catch (...) {}
    } else if (name == "MultiPV") {
        try { searcher_.set_multipv(std::stoi(value)); } catch (...) {}
    } else if (name == "UseNNUE") {
        nnue::set_enabled(value == "true" || value == "1");
    } else if (name == "UseNullMovePruning") {
        searcher_.set_null_move_pruning(value == "true" || value == "1");
    } else if (name == "LMRMode") {
        searcher_.set_lmr_mode(value == "Aggressive" ? LMRMode::Aggressive : LMRMode::Standard);
    } else if (name == "EvalFile") {
        if (nnue::load_network(value, false)) {
            println("info string Loaded NNUE: " + value);
        }
    } else if (name == "OwnBook") {
        book::set_enabled(value == "true" || value == "1");
    } else if (name == "BookBestMove") {
        book::set_best_move(value == "true" || value == "1");
    } else if (name == "TBFile") {
        if (tb::load(value)) {
            println("info string Loaded TB: " + value + " (up to " + std::to_string(tb::max_pieces()) + "-piece)");
        }
    } else if (name == "FortyMoveRule") {
        searcher_.set_rule40(value == "true" || value == "1");
    } else if (name == "MoveOverhead") {
        try { searcher_.set_move_overhead(std::stoi(value)); } catch (...) {}
    }
}

void UCIEngine::handle_go(const std::string& args) {
    std::istringstream iss(args);
    std::string tok;
    SearchLimits limits;

    while (iss >> tok) {
        if (tok == "perft") {
            int d = 6;
            iss >> d;
            auto t0 = std::chrono::steady_clock::now();
            uint64_t n = perft(board_, d);
            auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count();
            println("Nodes searched: " + std::to_string(n) + " (" + std::to_string(ms) + " ms)");
            return;
        } else if (tok == "depth") {
            iss >> limits.max_depth;
        } else if (tok == "movetime") {
            iss >> limits.movetime_ms;
        } else if (tok == "nodes") {
            iss >> limits.max_nodes;
        } else if (tok == "btime") {
            iss >> limits.btime_ms;
        } else if (tok == "wtime") {
            iss >> limits.wtime_ms;
        } else if (tok == "binc") {
            iss >> limits.binc_ms;
        } else if (tok == "winc") {
            iss >> limits.winc_ms;
        } else if (tok == "infinite") {
            limits.infinite = true;
        }
    }

    Board search_board = board_;
    search_thread_ = std::thread([this, search_board, limits]() mutable {
        SearchResult res = searcher_.search(search_board, limits);
        const SearchStats& stats = res.search_stats;
        std::ostringstream stats_line;
        stats_line << "info string searchstats"
                   << " negamax_nodes=" << stats.negamax_nodes
                   << " qsearch_nodes=" << stats.qsearch_nodes
                   << " tt_probes=" << stats.tt_probes
                   << " tt_hits=" << stats.tt_hits
                   << " tt_cutoffs=" << stats.tt_cutoffs
                   << " q_tt_probes=" << stats.q_tt_probes
                   << " q_tt_hits=" << stats.q_tt_hits
                   << " q_tt_cutoffs=" << stats.q_tt_cutoffs
                   << " move_nodes=" << stats.move_nodes
                   << " generated_moves=" << stats.generated_moves
                   << " searched_moves=" << stats.searched_moves
                   << " beta_cutoffs=" << stats.beta_cutoffs
                   << " first_move_cutoffs=" << stats.first_move_cutoffs
                   << " cutoff_index_sum=" << stats.cutoff_index_sum
                   << " cutoffs_2_3=" << stats.cutoffs_2_3
                   << " cutoffs_4_7=" << stats.cutoffs_4_7
                   << " cutoffs_8_plus=" << stats.cutoffs_8_plus
                   << " quiet_beta_cutoffs=" << stats.quiet_beta_cutoffs
                   << " tactical_beta_cutoffs=" << stats.tactical_beta_cutoffs
                   << " tt_move_first=" << stats.tt_move_first
                   << " tt_move_searched=" << stats.tt_move_searched
                   << " tt_move_cutoffs=" << stats.tt_move_cutoffs
                   << " lmr_attempts=" << stats.lmr_attempts
                   << " lmr_researches=" << stats.lmr_researches
                   << " lmr_aggressive_increments=" << stats.lmr_aggressive_increments
                   << " lmr_research_confirmed=" << stats.lmr_research_confirmed
                   << " lmr_research_refuted=" << stats.lmr_research_refuted
                   << " lmr_deeper_researches=" << stats.lmr_deeper_researches
                   << " lmr_shallower_researches=" << stats.lmr_shallower_researches
                   << " lmp_prunes=" << stats.lmp_prunes
                   << " futility_prunes=" << stats.futility_prunes
                   << " lmr_history_prunes=" << stats.lmr_history_prunes
                   << " lmr_futility_prunes=" << stats.lmr_futility_prunes
                   << " qsearch_move_nodes=" << stats.qsearch_move_nodes
                   << " qsearch_generated_moves=" << stats.qsearch_generated_moves
                   << " qsearch_searched_moves=" << stats.qsearch_searched_moves
                   << " qsearch_beta_cutoffs=" << stats.qsearch_beta_cutoffs;
        println(stats_line.str());
        println("bestmove " + res.best_move.to_pdn());
    });
}

void UCIEngine::handle_solve(const std::string& args) {
    int depth = 32;
    int time_ms = 5000;
    std::istringstream iss(args);
    std::string tok;
    while (iss >> tok) {
        if (tok == "depth") iss >> depth;
        else if (tok == "time") iss >> time_ms;
    }

    Board b = board_;
    SolverResult sr = searcher_.solve(b, depth, time_ms);
    const char* out_s = (sr.outcome == tb::WDL_WIN) ? "PROVEN WIN" :
                        (sr.outcome == tb::WDL_DRAW) ? "PROVEN DRAW" :
                        (sr.outcome == tb::WDL_LOSS) ? "PROVEN LOSS" : "UNPROVEN";
    std::ostringstream oss;
    oss << "solve outcome " << out_s
        << " bestmove " << sr.best_move.to_pdn()
        << " depth " << sr.depth
        << " nodes " << sr.nodes
        << " tbhits " << sr.tbhits
        << " time " << sr.elapsed_ms;
    println(oss.str());
}

int UCIEngine::run_bench(int depth) {
    // 16-position benchmark suite spanning opening, middlegame, tactical, and endgame
    const std::vector<std::string> fens = {
        "B:W21,22,23,24,25,26,27,28,29,30,31,32:B1,2,3,4,5,6,7,8,9,10,11,12",
        "B:W19,21,22,24,25,26,27,28,29,30,31,32:B1,2,3,4,5,6,7,9,10,11,12,15",
        "W:W18,21,23,24,25,26,27,28,29,30,31,32:B1,2,3,4,5,6,7,8,9,10,12,15",
        "B:W17,19,21,23,24,26,27,28,29,30,31,32:B1,2,3,4,5,6,7,10,11,12,13,15",
        "W:W14,20,21,23,25,26,27,28,29,30,31,32:B1,2,3,4,5,6,7,8,11,12,15,16",
        "B:W18,19,22,24,25,26,27,28,30,31,32:B1,2,3,4,5,6,7,9,11,12,14",
        "W:W17,18,21,24,25,26,27,30,31,32:B1,2,3,5,6,7,9,11,12,15",
        "B:W14,19,22,23,26,27,30,31,32:B1,2,3,6,7,8,10,11,15",
        "W:W15,18,21,25,26,29,31,32:B1,2,4,6,8,10,13,14",
        "B:W14,18,22,26,27,30,31:B2,3,6,9,10,11,15",
        "W:W13,18,22,25,30,31:B2,3,6,7,10,14",
        "B:WK6,18,22,26,30:B2,7,11,15,K27",
        "W:WK5,K14,22,26:B3,10,K19,K28",
        "B:WK10,K18,27:BK6,K22,14",
        "W:WK1,K14,23:B5,K19,K27",
        "B:WK6,K15,K24:BK18,K27"
    };

    bool prev_book = book::is_enabled();
    book::set_enabled(false);
    searcher_.clear_tt();

    uint64_t total_nodes = 0;
    uint64_t total_tbhits = 0;
    auto t0 = std::chrono::steady_clock::now();

    for (const auto& fen : fens) {
        Board b;
        if (!b.set_fen(fen)) continue;
        SearchLimits lim;
        lim.max_depth = depth;
        lim.silent = true;
        SearchResult r = searcher_.search(b, lim);
        total_nodes += r.nodes;
        total_tbhits += r.tbhits;
    }

    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    uint64_t nps = (ms > 0) ? (total_nodes * 1000ULL / static_cast<uint64_t>(ms)) : total_nodes;

    book::set_enabled(prev_book);

    println("===========================");
    println("Total time (ms) : " + std::to_string(ms));
    println("Nodes searched  : " + std::to_string(total_nodes));
    println("TB hits         : " + std::to_string(total_tbhits));
    println("Nodes/second    : " + std::to_string(nps));
    return 0;
}

} // namespace checkers
