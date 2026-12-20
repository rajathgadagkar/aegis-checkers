#include "book.hpp"
#include "movegen.hpp"

#include <algorithm>
#include <sstream>
#include <unordered_map>

namespace checkers {
namespace book {

namespace {

struct StoredMove {
    uint16_t packed;
    uint16_t weight;
};

std::unordered_map<uint64_t, std::vector<StoredMove>> g_book;
std::unordered_map<uint64_t, std::string> g_names;
bool g_initialized = false;
bool g_enabled = true;
bool g_best_only = false;

void add_line(const std::string& name, const std::string& moves_str, uint16_t weight) {
    Board b;
    b.set_startpos();

    std::istringstream iss(moves_str);
    std::string tok;
    int ply = 0;
    while (iss >> tok) {
        Move m;
        if (!b.parse_move(tok, m)) {
            break;
        }
        uint64_t key = b.hash();
        uint16_t pk = m.packed();
        auto& vec = g_book[key];
        bool found = false;
        for (auto& e : vec) {
            if (e.packed == pk) {
                e.weight = static_cast<uint16_t>(std::min<int>(65535, e.weight + weight));
                found = true;
                break;
            }
        }
        if (!found) {
            vec.push_back({pk, weight});
        }

        b.make_move(m);
        ++ply;
        if (ply >= 2 && !name.empty()) {
            g_names[b.hash()] = name;
        }
    }
}

} // namespace

void init() {
    if (g_initialized) return;
    g_initialized = true;

    // Classical & 3-Move Ballot Grandmaster English Draughts Repertoire
    // Strongest theoretical lines (proven draws with maximum winning chances)
    add_line("Old Fourteenth",       "11-15 23-19 8-11 22-17 4-8 25-22 9-13 27-23 6-9 23-18", 120);
    add_line("Old Fourteenth",       "11-15 23-19 8-11 22-17 9-13 17-14 10-17 21-14 15-18 19-15", 100);
    add_line("Single Corner",        "11-15 22-18 15x22 25x18 8-11 29-25 4-8 24-20 12-16 26-22", 115);
    add_line("Single Corner",        "11-15 22-18 15x22 25x18 12-16 29-25 9-13 18-14 10-17 21-14", 95);
    add_line("Cross",                "11-15 23-18 8-11 27-23 4-8 23-19 9-14 18x9 5x14 22-17", 110);
    add_line("Cross",                "11-15 23-18 9-14 18x9 5x14 22-17 8-11 25-22 11-16 24-19", 95);
    add_line("Switcher",             "11-15 21-17 9-13 25-21 8-11 17-14 10x17 21x14 6-9 23-18", 105);
    add_line("Switcher",             "11-15 21-17 9-13 25-21 8-11 23-18 6-9 27-23 9-14 18x9", 90);
    add_line("Laird and Lady",       "11-15 23-19 8-11 22-17 9-13 17-14 10x17 21x14 15-18 24-20", 100);
    add_line("Glasgow",              "11-15 23-19 8-11 22-17 11-16 24-20 16x23 27x11 7x16 20x11", 95);
    add_line("Ayrshire Lassie",      "11-15 24-20 8-11 28-24 4-8 23-19 15-18 22x15 11x18 26-22", 95);
    add_line("Defiance",             "11-15 23-19 9-14 27-23 8-11 22-18 15x22 25x9 5x14 29-25", 95);
    add_line("Souter",               "11-15 23-19 9-14 22-17 6-9 17-13 2-6 25-22 8-11 29-25", 90);
    add_line("Whilter",              "11-15 23-19 9-14 22-17 7-11 25-22 11-16 26-23 5-9 17-13", 90);
    add_line("Will o' the Wisp",     "11-15 23-19 9-13 22-18 15x22 25x18 5-9 27-23 10-14 29-25", 90);
    add_line("Alma",                 "11-15 23-19 8-11 22-17 3-8 25-22 11-16 26-23 7-11 30-25", 85);
    add_line("Dyke",                 "11-15 22-17 15-19 24x15 10x19 23x16 12x19 25-22 8-11 29-25", 90);
    add_line("Double Corner",        "9-14 22-18 5-9 25-22 11-16 24-19 8-11 22-17 4-8 29-25", 105);
    add_line("Double Corner",        "9-14 22-17 11-15 25-22 8-11 24-19 15x24 28x19 11-15 22-18", 95);
    add_line("Denny",                "10-14 22-18 11-15 18x11 8x15 24-19 15x24 28x19 7-10 25-22", 100);
    add_line("Denny",                "10-14 24-19 11-16 22-18 16-20 26-22 8-11 28-24 6-10 22-17", 90);
    add_line("Bristol",              "11-16 24-20 16-19 23x16 12x19 22-18 9-14 18x9 5x14 25-22", 95);
    add_line("Bristol Cross",        "11-16 23-18 16-20 24-19 8-11 19-15 10x19 22-17 7-10 25-22", 90);
    add_line("Paisley",              "11-16 24-19 8-11 22-18 4-8 25-22 16-20 22-17 9-13 18-14", 90);
    add_line("Edinburgh",            "9-13 22-18 10-15 25-22 6-9 24-20 11-16 28-24 8-11 29-25", 85);
    add_line("Edinburgh",            "9-13 23-19 11-15 22-17 13x22 25x11 8x15 27-23 6-9 23-18", 85);
    add_line("Dundee",               "12-16 24-20 8-12 28-24 9-14 22-18 3-8 25-22 16-19 23x16", 85);
    add_line("Kelso",                "10-15 21-17 11-16 17-13 16-20 24-19 15x24 28x19 8-11 22-18", 95);
    add_line("Kelso",                "10-15 22-18 15x22 25x18 11-15 18x11 8x15 24-19 15x24 28x19", 95);
    add_line("Kelso Exchange",       "10-15 22-18 15x22 25x18 6-10 29-25 10-15 24-19 15x24 28x19", 90);
    add_line("Second Double Corner", "11-15 24-19 15x24 28x19 8-11 22-18 11-16 25-22 16-20 22-17", 105);
    add_line("Second Double Corner", "11-15 24-19 15x24 28x19 9-14 22-18 5-9 26-22 8-11 27-24", 100);
    add_line("Maid of the Mill",     "11-15 22-17 8-11 17-13 15-18 23-14 9x18 24-20 10-14 26-23", 95);
    add_line("Centre",               "11-15 23-19 8-11 22-17 15-18 24-20 11-15 28-24 4-8 26-23", 95);
    add_line("Fife",                 "11-15 23-19 9-14 22-17 5-9 17-13 14-18 19-16 12x19 26-23", 90);
    add_line("Pioneer",              "11-15 22-17 9-13 25-22 8-11 24-19 15x24 28x19 11-15 29-25", 90);
    add_line("Nailor",               "11-15 23-19 8-11 26-23 9-14 22-17 11-16 24-20 7-11 31-26", 85);
    add_line("Crescent Cross",       "11-15 23-18 8-11 26-23 9-14 18x9 5x14 22-17 15-18 24-20", 85);
    add_line("Octopus",              "11-15 21-17 9-13 25-21 8-11 24-19 15x24 28x19 11-15 22-18", 90);
    add_line("Wagram",               "11-15 22-17 9-13 24-20 13-17 21x14 10x17 25-22 8-11 29-25", 85);
    add_line("Waterloo",             "11-15 23-18 8-11 27-23 11-16 18-14 9x18 22x8 4x11 25-22", 85);
    add_line("White Dyke",           "11-15 22-17 8-11 17-14 10x17 21x14 9x18 23x14 15-18 24-20", 90);
    add_line("Denny 10-14 23-19",    "10-14 23-19 11-16 26-23 9-13 22-17 13x22 25x18x9 16x23 27x18", 90);
    add_line("Denny 10-14 22-17",    "10-14 22-17 7-10 17-13 3-7 25-22 14-17 21x14 9x18x25 29x22", 85);
    add_line("Double Corner 9-14 24-19", "9-14 24-19 11-15 22-18 15x24 18x9 5x14 28x19 8-11 25-22", 95);
    add_line("Double Corner 9-14 23-19", "9-14 23-19 11-15 22-17 5-9 17-13 14-18 19-16 12x19 26-23", 90);
    add_line("Edinburgh 9-13 24-20", "9-13 24-20 11-15 22-18 15x22 25x18 10-15 28-24 6-9 29-25", 85);
    add_line("Edinburgh 9-13 21-17", "9-13 21-17 5-9 25-21 11-15 23-18 15-19 24x15 10x19 27-23", 85);
    add_line("Bristol 11-16 22-18",  "11-16 22-18 8-11 25-22 10-14 24-19 16-20 29-25 4-8 22-17", 90);
    add_line("Bristol 11-16 21-17",  "11-16 21-17 9-13 25-21 16-20 24-19 8-11 22-18 4-8 29-25", 85);
    add_line("Dundee 12-16 22-18",   "12-16 22-18 16-20 24-19 8-12 25-22 10-14 29-25 4-8 22-17", 85);
    add_line("Dundee 12-16 21-17",   "12-16 21-17 9-13 24-20 16-19 23x16 11x20 25-21 8-11 22-18", 85);
    add_line("Kelso 10-15 23-19",    "10-15 23-19 6-10 22-17 11-16 17-13 16-23 26x19 8-11 25-22", 90);
    add_line("Kelso 10-15 24-20",    "10-15 24-20 7-10 22-18 15x22 25x18 9-14 18x9 5x14 28-24", 90);
    add_line("Kelso 10-15 24-19",    "10-15 24-19 15x24 28x19 6-10 22-17 11-15 17-13 15x24 27x20", 90);
    add_line("Old Fourteenth",       "11-15 23-19 8-11 22-17 4-8 17-13 15-18 24-20 11-15 28-24", 100);
    add_line("Single Corner",        "11-15 22-18 15x22 25x18 9-13 29-25 10-14 18x9 5x14 24-20", 100);
    add_line("Cross",                "11-15 23-18 8-11 27-23 11-16 23-19 16x23 26x19 9-14 18x9", 95);
    add_line("Switcher",             "11-15 21-17 9-13 25-21 8-11 17-14 10x17 21x14 15-18 22x15", 95);
    add_line("Second Double Corner", "11-15 24-19 15x24 28x19 8-11 22-18 10-14 25-22 11-16 27-24", 95);
}

void set_enabled(bool enabled) { g_enabled = enabled; }
bool is_enabled() { return g_enabled; }
void set_best_move(bool best_only) { g_best_only = best_only; }
bool best_move_only() { return g_best_only; }

bool probe(const Board& b, Move& out_move, uint64_t rng_seed) {
    if (!g_enabled) return false;
    auto it = g_book.find(b.hash());
    if (it == g_book.end() || it->second.empty()) return false;

    MoveList legal;
    generate_moves(b, legal);
    if (legal.empty()) return false;

    std::vector<std::pair<Move, uint32_t>> candidates;
    uint32_t max_w = 0;
    for (const auto& sm : it->second) {
        for (int i = 0; i < legal.count; ++i) {
            if (legal[i].packed() == sm.packed) {
                candidates.push_back({legal[i], sm.weight});
                if (sm.weight > max_w) max_w = sm.weight;
                break;
            }
        }
    }
    if (candidates.empty()) return false;

    if (g_best_only) {
        for (const auto& c : candidates) {
            if (c.second == max_w) {
                out_move = c.first;
                return true;
            }
        }
    }

    // Quality-filtered weighted sampling (ignore moves < max_w / 3)
    uint32_t total = 0;
    uint32_t cutoff = max_w / 3;
    for (const auto& c : candidates) {
        if (c.second >= cutoff) total += c.second;
    }
    if (total == 0) {
        out_move = candidates[0].first;
        return true;
    }

    uint64_t r = rng_seed ? rng_seed : (b.hash() ^ 0x9E3779B97F4A7C15ULL);
    r ^= r >> 12; r ^= r << 25; r ^= r >> 27;
    uint32_t pick = static_cast<uint32_t>((r * 2685821657736338717ULL) % total);

    uint32_t acc = 0;
    for (const auto& c : candidates) {
        if (c.second < cutoff) continue;
        acc += c.second;
        if (pick < acc) {
            out_move = c.first;
            return true;
        }
    }
    out_move = candidates[0].first;
    return true;
}

std::string opening_name(const Board& b) {
    auto it = g_names.find(b.hash());
    return (it != g_names.end()) ? it->second : "";
}

size_t position_count() {
    return g_book.size();
}

} // namespace book
} // namespace checkers
