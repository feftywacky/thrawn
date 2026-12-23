#ifndef THREADING_H
#define THREADING_H

#include <atomic>
#include <array>
#include <cstdint>
#include <utility>
#include <vector>
#include "position.h"
#include "constants.h"

// Highest iterative deepening depth the main thread has fully completed in the
// current search, or 0 if none. communicate() reads it to refuse a hard-bound
// abort before there is a searched move to return.
extern std::atomic<int> main_completed_depth;

// Final root score of the previous search, i.e. of our previous move, or
// TM_SCORE_UNKNOWN at the start of a game. Feeds the time manager's score-trend
// term; reset on "ucinewgame".
extern int previous_root_score;
constexpr int TM_SCORE_UNKNOWN = SEARCH_INFINITY;

// Node budgets for the main thread, 0 = none. `soft` stops iterative deepening
// once a completed iteration has spent that many nodes; `hard` aborts the
// search wherever it is (but never before depth 1 has completed, so there is
// always a searched move). Used by datagen, which has no clock.
extern std::uint64_t search_soft_nodes;
extern std::uint64_t search_hard_nodes;
// Suppresses every "info"/"bestmove" line and the stdin poll during search.
extern bool search_silent;

constexpr int PAWN_HISTORY_SIZE = 1024;
constexpr int LOW_PLY_HISTORY_SIZE = 4;

// Squares the side not to move attacks, split by attacker class so move
// ordering can tell a piece attacked by something cheaper than itself.
struct ThreatInfo {
    uint64_t all;
    uint64_t byPawn;
    uint64_t byMinor;
    uint64_t byRook;
};

struct RootMove {
    int move;
    int bound;
    bool completed;

    RootMove();
};

class ThreadData {
public:
    // PV storage: one array for PV lengths and a 2D array for the PV lines.
    std::array<int, MAX_DEPTH> pv_length;
    std::array<std::array<int, MAX_DEPTH>, MAX_DEPTH> pv_table;

    // Killer, history, and counter-move ordering tables.
    std::array<std::array<int, MAX_DEPTH>, KILLER_MOVES> killer_moves;
    // [side][from attacked][to attacked][from][to]: the same move is a
    // different proposition when it steps out of, or into, an attack.
    std::array<
        std::array<
            std::array<std::array<std::array<int16_t, BOARD_SIZE>, BOARD_SIZE>, 2>,
            2>,
        2> quiet_history;
    // [plies back - 1][previous piece][previous to][piece][to]. int16_t so the
    // two tables together cost what the single int table did.
    std::array<
        std::array<
            std::array<
                std::array<std::array<int16_t, BOARD_SIZE>, HISTORY_SIZE>,
                BOARD_SIZE>,
            HISTORY_SIZE>,
        SEARCH_CONTINUATION_HISTORY_PLIES * SEARCH_CONTINUATION_HISTORY_KINDS> continuation_history;
    std::array<std::array<std::array<int16_t, HISTORY_SIZE>, BOARD_SIZE>, HISTORY_SIZE> capture_history;
    std::array<std::array<int16_t, SEARCH_CORRECTION_HISTORY_SIZE>, 2> correction_history;
    // [side to move][colour whose non-pawn pieces form the key][index]
    std::array<std::array<std::array<int16_t, SEARCH_CORRECTION_HISTORY_SIZE>, 2>, 2>
        nonpawn_correction_history;
    // [side to move][index], keyed on knights, bishops and kings.
    std::array<std::array<int16_t, SEARCH_CORRECTION_HISTORY_SIZE>, 2> minor_correction_history;
    // [piece 2 plies back][its target][piece 1 ply back][its target]
    std::array<
        std::array<
            std::array<std::array<int16_t, BOARD_SIZE>, HISTORY_SIZE>,
            BOARD_SIZE>,
        HISTORY_SIZE> continuation_correction_history;
    // The same with the piece 4 plies back.
    std::array<
        std::array<
            std::array<std::array<int16_t, BOARD_SIZE>, HISTORY_SIZE>,
            BOARD_SIZE>,
        HISTORY_SIZE> continuation4_correction_history;
    // Keyed on what is attacked, and on the pieces that are left.
    std::array<std::array<int16_t, SEARCH_CORRECTION_HISTORY_SIZE>, 2> threat_correction_history;
    std::array<std::array<int16_t, SEARCH_CORRECTION_HISTORY_SIZE>, 2> material_correction_history;
    std::array<std::array<int, BOARD_SIZE>, HISTORY_SIZE> counter_moves;
    // [pawn structure][piece][to]
    std::array<std::array<std::array<int16_t, BOARD_SIZE>, HISTORY_SIZE>, PAWN_HISTORY_SIZE>
        pawn_history;
    // [ply][from][to], for the few plies next to the root; one search only.
    std::array<std::array<std::array<int16_t, BOARD_SIZE>, BOARD_SIZE>, LOW_PLY_HISTORY_SIZE>
        low_ply_history;
    std::array<int, MAX_DEPTH> ply_moves;
    std::array<int, MAX_DEPTH> static_eval_stack;
    std::array<bool, MAX_DEPTH> in_check_stack;
    std::array<ThreatInfo, MAX_DEPTH> threats;
    std::array<int, MAX_DEPTH> pawn_index;
    std::array<int, MAX_DEPTH> move_count_stack;
    // History of the quiet move played at each ply, 0 for any other.
    std::array<int, MAX_DEPTH> history_stack;
    // How well table moves have done lately.
    int16_t table_move_history;
    // By from- and to-square: what a quiet move did to the evaluation on
    // average, in 32nds of a centipawn from the side that played it.
    std::array<std::array<std::array<int16_t, BOARD_SIZE>, BOARD_SIZE>, 2> swing_history;
    std::array<int, MAX_DEPTH> reduction_stack;
    std::array<int, MAX_DEPTH + 4> cutoff_count;
    std::array<bool, MAX_DEPTH> tt_pv_stack;
    // The move that refuted a singular search at this ply.
    std::array<int, MAX_DEPTH> singular_reply;
    std::array<std::array<int16_t, BOARD_SIZE>, HISTORY_SIZE> piece_to_history;
    // The last move that cut a node off at this ply.
    std::array<int, MAX_DEPTH> cutoff_move;
    // What the null move showed the opponent takes at this ply, or null_sq.
    std::array<int, MAX_DEPTH> null_threat;
    // Set for a quiescence search entered from the main search.
    bool quiescence_entry;
    // How many plies of quiescence lie above the current node.
    int qs_depth;
    // Width of the root window in progress.
    int root_delta;

    // Flags used for move ordering and search heuristics.
    bool follow_pv_flag;
    // Plies below this one may not use null-move pruning. Non-zero only while a
    // null-move verification search is running, so that the verification cannot
    // null-move its way back to the fail-high it exists to check. Whether a node
    // follows a null move is read off ply_moves, not from here.
    int nmpMinPly;

    long long nodes;
    // Ticks down to the next communicate() poll on the main thread.
    int check_counter;

    int thread_id;
    // Depth of the iteration in progress, used to bound extension chains.
    int root_depth;
    int final_depth;
    int final_score;
    int final_bound;
    // [side to move] what the search adds to its evals because of how the
    // previous iteration stands.
    std::array<int, 2> optimism{0, 0};
    std::vector<RootMove> root_moves;
    std::vector<RootMove> iteration_root_moves;

    // (move, nodes) for each root move, accumulated over the whole search rather
    // than per iteration - the time manager wants the share of the total tree a
    // root move has cost.
    // Kept separate from iteration_root_moves, which is cleared on every
    // aspiration re-search. Linear scan: a root has at most a few dozen moves.
    std::vector<std::pair<int, long long>> root_move_nodes;

    // Constructor initializes all arrays to zero and flags to false.
    ThreadData();

    // Reset the per-search state. Move-ordering and correction histories are
    // deliberately kept: what was learned searching the previous move is still
    // true of this position's subtree.
    void resetThreadData();

    // Wipe the learned tables. Only on a new game (and between bench positions).
    void clearHistory();

    void recordRootMove(int move, int bound);

    void addRootNodes(int move, long long nodes);
    long long rootNodes(int move) const;
};

void smp_worker_thread_func(thrawn::Position* pos, int threadID, int maxDepth);

// search position entry point
void search_position_threaded(thrawn::Position* pos, int depth, int numThreads);

struct SearchResult {
    ThreadData* thread;
    int thread_id;
    int move;
    int score;
    int depth;
    int pv_length;
    bool has_move;
    std::array<int, MAX_DEPTH> pv;

    SearchResult();
};

SearchResult select_best_thread(ThreadData threadDatas[], int numThreads);

#endif // THREADING_H
