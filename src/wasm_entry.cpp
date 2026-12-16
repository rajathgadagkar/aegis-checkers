#include "bitboard.hpp"
#include "board.hpp"
#include "book.hpp"
#include "eval.hpp"
#include "movegen.hpp"
#include "nnue.hpp"
#include "search.hpp"
#include "tb.hpp"
#include "uci.hpp"
#include "zobrist.hpp"

#include <memory>
#include <sstream>
#include <string>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define AEGIS_EXPORT extern "C" EMSCRIPTEN_KEEPALIVE
#else
#define AEGIS_EXPORT extern "C"
#endif

namespace {

std::unique_ptr<checkers::Searcher> g_searcher;
std::string g_last_result;
bool g_initialized = false;

} // namespace

AEGIS_EXPORT int aegis_init(int tt_mb) {
    if (!g_initialized) {
        checkers::bb::init();
        checkers::zobrist::init();
        checkers::book::init();
        checkers::tb::init();
        g_initialized = true;
    }
    int mb = (tt_mb >= 4 && tt_mb <= 128) ? tt_mb : 16;
    g_searcher = std::make_unique<checkers::Searcher>(static_cast<size_t>(mb), 1);
    return 1;
}

AEGIS_EXPORT int aegis_load_nnue(const char* path) {
    if (!path || !*path) return 0;
    if (checkers::nnue::load_network(path, true)) {
        checkers::nnue::set_enabled(true);
        return 1;
    }
    return 0;
}

AEGIS_EXPORT int aegis_load_tb(const char* path) {
    if (!path || !*path) return 0;
    return checkers::tb::load(path) ? 1 : 0;
}

AEGIS_EXPORT int aegis_nnue_active() {
    return (checkers::nnue::is_enabled() && checkers::nnue::is_loaded()) ? 1 : 0;
}

AEGIS_EXPORT int aegis_tb_max_pieces() {
    return checkers::tb::max_pieces();
}

AEGIS_EXPORT const char* aegis_version() {
    return checkers::UCIEngine::ENGINE_VERSION;
}

AEGIS_EXPORT void aegis_set_multipv(int n) {
    if (g_searcher) g_searcher->set_multipv(n);
}

AEGIS_EXPORT void aegis_set_rule40(int enabled) {
    if (g_searcher) g_searcher->set_rule40(enabled != 0);
}

AEGIS_EXPORT void aegis_set_book(int enabled) {
    checkers::book::set_enabled(enabled != 0);
}

AEGIS_EXPORT void aegis_clear_tt() {
    if (g_searcher) g_searcher->clear_tt();
}

AEGIS_EXPORT const char* aegis_tb_probe(const char* fen) {
    if (!g_initialized) aegis_init(16);
    checkers::Board b;
    if (!fen || !b.set_fen(fen)) {
        g_last_result = "UNKNOWN";
        return g_last_result.c_str();
    }
    checkers::tb::WDL w = checkers::tb::probe(b);
    g_last_result = (w == checkers::tb::WDL_WIN) ? "WIN" :
                    (w == checkers::tb::WDL_DRAW) ? "DRAW" :
                    (w == checkers::tb::WDL_LOSS) ? "LOSS" : "UNKNOWN";
    return g_last_result.c_str();
}

AEGIS_EXPORT const char* aegis_opening_name(const char* fen) {
    if (!g_initialized) aegis_init(16);
    checkers::Board b;
    if (!fen || !b.set_fen(fen)) {
        g_last_result = "";
        return g_last_result.c_str();
    }
    g_last_result = checkers::book::opening_name(b);
    return g_last_result.c_str();
}

AEGIS_EXPORT const char* aegis_search(const char* fen, int max_depth, int movetime_ms,
                                      int btime_ms, int wtime_ms, int binc_ms, int winc_ms) {
    if (!g_initialized || !g_searcher) aegis_init(16);

    checkers::Board b;
    if (!fen || !b.set_fen(fen)) {
        g_last_result = "none|0|0|0|0|0|UNKNOWN|";
        return g_last_result.c_str();
    }

    checkers::SearchLimits lim;
    lim.max_depth   = (max_depth > 0 && max_depth <= 64) ? max_depth : 64;
    lim.movetime_ms = movetime_ms > 0 ? movetime_ms : 0;
    lim.btime_ms    = btime_ms > 0 ? btime_ms : 0;
    lim.wtime_ms    = wtime_ms > 0 ? wtime_ms : 0;
    lim.binc_ms     = binc_ms > 0 ? binc_ms : 0;
    lim.winc_ms     = winc_ms > 0 ? winc_ms : 0;
    lim.silent      = false;

    checkers::SearchResult res = g_searcher->search(b, lim);

    const char* tb_str = (res.root_tb == checkers::tb::WDL_WIN) ? "WIN" :
                         (res.root_tb == checkers::tb::WDL_DRAW) ? "DRAW" :
                         (res.root_tb == checkers::tb::WDL_LOSS) ? "LOSS" : "UNKNOWN";

    std::ostringstream oss;
    oss << (res.best_move.is_null() ? std::string("none") : res.best_move.to_pdn())
        << '|' << res.score
        << '|' << res.depth
        << '|' << res.nodes
        << '|' << res.tbhits
        << '|' << res.elapsed_ms
        << '|' << tb_str
        << '|';
    for (size_t i = 0; i < res.pv.size(); ++i) {
        if (i > 0) oss << ' ';
        oss << res.pv[i].to_pdn();
    }
    g_last_result = oss.str();
    return g_last_result.c_str();
}

AEGIS_EXPORT const char* aegis_solve(const char* fen, int max_depth, int movetime_ms) {
    if (!g_initialized || !g_searcher) aegis_init(16);

    checkers::Board b;
    if (!fen || !b.set_fen(fen)) {
        g_last_result = "UNKNOWN|none|0|0|0|0|";
        return g_last_result.c_str();
    }

    checkers::SolverResult sr = g_searcher->solve(b, max_depth > 0 ? max_depth : 32,
                                                  movetime_ms > 0 ? movetime_ms : 5000);
    const char* out_s = (sr.outcome == checkers::tb::WDL_WIN) ? "WIN" :
                        (sr.outcome == checkers::tb::WDL_DRAW) ? "DRAW" :
                        (sr.outcome == checkers::tb::WDL_LOSS) ? "LOSS" : "UNKNOWN";

    std::ostringstream oss;
    oss << out_s
        << '|' << (sr.best_move.is_null() ? std::string("none") : sr.best_move.to_pdn())
        << '|' << sr.depth
        << '|' << sr.nodes
        << '|' << sr.tbhits
        << '|' << sr.elapsed_ms
        << '|';
    for (size_t i = 0; i < sr.pv.size(); ++i) {
        if (i > 0) oss << ' ';
        oss << sr.pv[i].to_pdn();
    }
    g_last_result = oss.str();
    return g_last_result.c_str();
}
