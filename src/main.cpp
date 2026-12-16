#include "uci.hpp"

#include <string>

int main(int argc, char** argv) {
    checkers::UCIEngine engine;
    if (argc >= 2 && std::string(argv[1]) == "bench") {
        int depth = (argc >= 3) ? std::stoi(argv[2]) : 12;
        return engine.run_bench(depth);
    }
    engine.loop();
    return 0;
}
