#include "bitboard.hpp"
#include "tb.hpp"
#include "zobrist.hpp"

#include <chrono>
#include <iostream>
#include <string>
#include <thread>

int main(int argc, char** argv) {
    checkers::bb::init();
    checkers::zobrist::init();

    int max_pieces = 4;
    int threads = static_cast<int>(std::thread::hardware_concurrency());
    if (threads < 1) threads = 1;
    std::string out_path = "tablebases/aegis-4pc.tb";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--pieces" && i + 1 < argc) {
            max_pieces = std::stoi(argv[++i]);
        } else if (arg == "--threads" && i + 1 < argc) {
            threads = std::stoi(argv[++i]);
        } else if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (arg == "--help") {
            std::cout << "Usage: aegis-tbgen [--pieces 2..6] [--threads N] [--out path.tb]\n";
            return 0;
        }
    }

    std::cout << "AegisCheckers Retrograde Endgame Tablebase Generator\n";
    std::cout << "Generating exact 2.." << max_pieces << "-piece WDL database (" << threads << " threads)...\n";

    auto t0 = std::chrono::steady_clock::now();
    if (!checkers::tb::generate(max_pieces, threads, true)) {
        std::cerr << "Error: failed to generate tablebase.\n";
        return 1;
    }
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();

    auto st = checkers::tb::stats();
    std::cout << "\nCompleted in " << ms << " ms\n";
    std::cout << "Slices: " << st.total_slices
              << " | Positions: " << st.total_positions
              << " | W=" << st.wins << " D=" << st.draws << " L=" << st.losses << "\n";

    if (!checkers::tb::save(out_path)) {
        std::cerr << "Error: failed to save to " << out_path << "\n";
        return 1;
    }
    std::cout << "Saved compressed tablebase to " << out_path << "\n";
    return 0;
}
