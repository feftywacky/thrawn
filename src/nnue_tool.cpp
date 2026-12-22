#include "nnue_tool.h"

#include "bitboard.h"
#include "constants.h"
#include "fen.h"
#include "move_generator.h"
#include "move_helpers.h"
#include "nnue.h"
#include "search.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

std::string move_to_string(int move) {
    std::string text;
    text += square_to_coordinates[get_move_source(move)];
    text += square_to_coordinates[get_move_target(move)];
    if (const int promoted = get_promoted_piece(move))
        text += static_cast<char>(std::tolower(ascii_pieces[promoted]));
    return text;
}

// Enters a child node the way the search does.
struct ChildScope {
    thrawn::Position* pos;
    explicit ChildScope(thrawn::Position* position) : pos(position) {
        pos->ply++;
        pos->repetition_index++;
        pos->repetition_table[pos->repetition_index] = pos->zobristKey;
    }
    ~ChildScope() {
        pos->ply--;
        pos->repetition_index--;
    }
};

std::vector<std::string> read_fens() {
    std::vector<std::string> fens;
    std::string line;
    while (std::getline(std::cin, line)) {
        const auto first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos)
            continue;
        const auto last = line.find_last_not_of(" \t\r\n");
        fens.push_back(line.substr(first, last - first + 1));
    }
    return fens;
}

// Visits every node to `depth`, evaluating each one when `evaluate` is set.
// `sum` keeps the evaluations observable.
uint64_t walk(thrawn::Position* pos, int depth, bool evaluate, int64_t& sum) {
    uint64_t nodes = 1;
    if (evaluate)
        sum += nnue_evaluate(pos);
    if (depth <= 0 || pos->ply >= MAX_DEPTH - 1)
        return nodes;

    MoveList moves;
    generate_moves(pos, all_moves, moves);
    for (int move : moves) {
        ChildScope child(pos);
        if (!make_move_on_board(pos, move, all_moves, pos->ply))
            continue;
        nodes += walk(pos, depth - 1, evaluate, sum);
        unmake_move(pos, pos->ply);
    }
    return nodes;
}

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

int run_speed(const std::vector<std::string>& fens, int depth) {
    thrawn::Position scratch;
    int64_t sum = 0;
    uint64_t nodes = 0;
    double walk_seconds = 0.0;
    double eval_seconds = 0.0;

    // Each tree is walked twice: once only making and unmaking moves, once
    // evaluating every node as well. The difference is the cost of evaluation.
    for (const std::string& fen : fens) {
        parse_fen(&scratch, fen.c_str());
        auto start = std::chrono::steady_clock::now();
        walk(&scratch, depth, false, sum);
        walk_seconds += seconds_since(start);

        parse_fen(&scratch, fen.c_str());
        start = std::chrono::steady_clock::now();
        nodes += walk(&scratch, depth, true, sum);
        eval_seconds += seconds_since(start);
    }

    const double net_seconds = std::max(eval_seconds - walk_seconds, 1e-9);
    const NnueCacheStats stats = nnue_cache_stats(&scratch);
    std::cout << "positions        " << fens.size() << " (depth " << depth << ")\n";
    std::cout << "evaluations      " << nodes << "\n";
    std::cout << "ns / evaluation  " << 1e9 * net_seconds / static_cast<double>(nodes) << "\n";
    std::cout << "evaluations / s  " << static_cast<uint64_t>(static_cast<double>(nodes) / net_seconds) << "\n";
    std::cout << "encoder cache    " << stats.pk_probes << " probes, "
              << 100.0 * static_cast<double>(stats.pk_misses) / static_cast<double>(std::max<uint64_t>(stats.pk_probes, 1))
              << "% missed\n";
    std::cout << "checksum         " << sum << "\n";
    return 0;
}

// Walks the tree below `pos` with the search's own make/unmake (null moves
// included) and checks at every node that the incrementally maintained
// evaluation is bit-identical to a from-scratch scalar one. Stops after
// `max_nodes` interior nodes; `error` names the path to the first mismatch.
bool verify_tree(thrawn::Position* pos, int depth, int max_nodes, int& visited_nodes, std::string& error) {
    if (!nnue_verify_position(pos, &error))
        return false;
    if (depth <= 0 || visited_nodes >= max_nodes || pos->ply >= MAX_DEPTH - 1)
        return true;
    ++visited_nodes;

    if (!side_to_move_in_check(pos) && !noMajorsOrMinorsPieces(pos)) {
        ChildScope child(pos);
        make_null_move(pos, pos->ply);
        const bool ok = verify_tree(pos, depth - 1, max_nodes, visited_nodes, error);
        unmake_null_move(pos, pos->ply);
        if (!ok) {
            error = "after null move: " + error;
            return false;
        }
    }

    MoveList moves;
    generate_moves(pos, all_moves, moves);
    for (int move : moves) {
        if (visited_nodes >= max_nodes)
            break;
        ChildScope child(pos);
        if (!make_move_on_board(pos, move, all_moves, pos->ply))
            continue;
        const bool ok = verify_tree(pos, depth - 1, max_nodes, visited_nodes, error);
        unmake_move(pos, pos->ply);
        if (!ok) {
            error = "after move " + move_to_string(move) + ": " + error;
            return false;
        }
    }
    return true;
}

}  // namespace

int nnue_tool_main(int argc, char** argv) {
    const std::string command = argc > 0 ? argv[0] : "";
    if (!nnue_loaded()) {
        std::cerr << "no network loaded\n";
        return 1;
    }
    if (command != "trace" && command != "features" && command != "verify" && command != "speed") {
        std::cerr << "usage: thrawn nnue trace|features|verify [depth] [nodes]|speed [depth]   (FENs on stdin)\n";
        return 1;
    }

    const std::vector<std::string> fens = read_fens();
    if (command == "speed")
        return run_speed(fens, argc > 1 ? std::atoi(argv[1]) : 3);

    thrawn::Position scratch;
    const int depth = argc > 1 ? std::atoi(argv[1]) : 3;
    const int max_nodes = argc > 2 ? std::atoi(argv[2]) : 20000;
    int failures = 0;
    long long verified = 0;

    for (const std::string& fen : fens) {
        parse_fen(&scratch, fen.c_str());
        if (command == "trace") {
            std::cout << nnue_trace_line(&scratch) << " | " << fen << "\n";
        } else if (command == "features") {
            std::cout << fen << " ; " << nnue_feature_line(&scratch) << "\n";
        } else {
            int visited = 0;
            std::string error;
            if (!verify_tree(&scratch, depth, max_nodes, visited, error)) {
                ++failures;
                std::cout << "FAILED " << fen << " : " << error << "\n";
            }
            verified += visited;
        }
    }

    if (command == "verify") {
        std::cout << "verified " << fens.size() << " positions, " << verified << " interior nodes, depth "
                  << depth << ": " << failures << " failures\n";
    }
    return failures == 0 ? 0 : 1;
}
