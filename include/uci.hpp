#pragma once

#include "board.hpp"
#include "search.hpp"

#include <mutex>
#include <string>
#include <thread>

namespace checkers {

class UCIEngine {
public:
    static constexpr const char* ENGINE_NAME    = "AegisCheckers";
    static constexpr const char* ENGINE_VERSION = "2.4.0";
    static constexpr const char* ENGINE_AUTHOR  = "Rajath Gadagkar";

    UCIEngine();
    ~UCIEngine();

    void loop();
    int run_bench(int depth = 12);

private:
    void handle_command(const std::string& line);
    void handle_position(const std::string& args);
    int last_position_applied_ = 0;
    int last_position_expected_ = 0;
    void handle_go(const std::string& args);
    void handle_setoption(const std::string& args);
    void handle_solve(const std::string& args);
    void stop_search_thread();
    void println(const std::string& s);

    Board board_;
    Searcher searcher_;
    std::thread search_thread_;
    std::mutex io_mtx_;
    bool quit_ = false;
};

} // namespace checkers
