#include "threading.h"
#include "search.h"         // for negamax, quiescence, etc.
#include "uci.h"            // for 'stopped', 'communicate()', etc.
#include "move_generator.h"
#include "move_helpers.h"
#include "transposition_table.h"
#include "globals.h"
#include "timeman.h"
#include "switches.h"
#include <thread>
#include <iostream>
#include <atomic>
#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <memory>
#include <vector>

#if !defined(_WIN32)
#include <pthread.h>
#endif

std::atomic<int> main_completed_depth{0};
int previous_root_score = TM_SCORE_UNKNOWN;
std::uint64_t search_soft_nodes = 0;
std::uint64_t search_hard_nodes = 0;
bool search_silent = false;

namespace {

constexpr std::size_t kSearchThreadStackSize = 8U * 1024U * 1024U;

// The positions the search threads work on, one per thread. They outlive the
// search: a position's NNUE caches (accumulator refresh entries and pawn
// encoder outputs) are exact for what they key on, so they serve every later
// search with the same network, and the searches of one game walk mostly the
// same pawn structures. Assigning to a position keeps its caches.
std::vector<std::unique_ptr<thrawn::Position>> searchPositions;

#if !defined(_WIN32)
struct SearchThreadContext {
    thrawn::Position* pos = nullptr;
    int thread_id = 0;
    int max_depth = 0;
};

void* search_thread_entry(void* rawContext) {
    auto* context = static_cast<SearchThreadContext*>(rawContext);
    smp_worker_thread_func(context->pos, context->thread_id, context->max_depth);
    return nullptr;
}

bool start_search_thread(pthread_t& thread, SearchThreadContext& context) {
    pthread_attr_t attr;
    if (pthread_attr_init(&attr) != 0) {
        return false;
    }

    const int stackResult = pthread_attr_setstacksize(&attr, kSearchThreadStackSize);
    const int createResult = stackResult == 0
        ? pthread_create(&thread, &attr, search_thread_entry, &context)
        : stackResult;
    pthread_attr_destroy(&attr);
    return createResult == 0;
}
#endif

} // namespace

static int uci_mate_score(int score) {
    if (score >= mateScore) {
        return (mateVal - score + 1) / 2;
    }

    if (score <= -mateScore) {
        return -((mateVal + score) / 2);
    }

    return 0;
}

static std::uint64_t exact_node_total(int numThreads) {
    std::uint64_t nodes = 0;
    for (int i = 0; i < numThreads; ++i) {
        nodes += static_cast<std::uint64_t>(threadDatas[i].nodes);
    }
    return nodes;
}

RootMove::RootMove()
    : move(0), bound(BOUND_NONE), completed(false)
{
}

SearchResult::SearchResult()
    : thread(nullptr), thread_id(0), move(0), score(-SEARCH_INFINITY), depth(0),
      pv_length(0), has_move(false)
{
    pv.fill(0);
}

ThreadData::ThreadData() {
    clearHistory();
    resetThreadData();
}

void ThreadData::clearHistory() {
    quiet_history = {};
    continuation_history = {};
    if (SwContInit) {
        int16_t* entry = &continuation_history[0][0][0][0][0];
        std::fill(entry, entry + sizeof(continuation_history) / sizeof(int16_t), static_cast<int16_t>(-500));
    }
    capture_history = {};
    piece_to_history = {};
    table_move_history = 0;
    swing_history = {};
    correction_history = {};
    nonpawn_correction_history = {};
    minor_correction_history = {};
    continuation_correction_history = {};
    continuation4_correction_history = {};
    threat_correction_history = {};
    material_correction_history = {};
    std::memset(&pawn_history, 0, sizeof(pawn_history));
    for (auto &row : counter_moves)
        row.fill(0);
}

void ThreadData::resetThreadData() {
    pv_length.fill(0);
    for (auto &row : pv_table)
        row.fill(0);
    for (auto &row : killer_moves)
        row.fill(0);
    ply_moves.fill(0);
    static_eval_stack.fill(no_hashmap_entry);
    in_check_stack.fill(false);
    threats.fill(ThreatInfo{0, 0, 0, 0});
    std::memset(&low_ply_history, 0, sizeof(low_ply_history));
    if (SwHistAge) {
        int16_t* entry = &quiet_history[0][0][0][0][0];
        for (std::size_t i = 0; i < sizeof(quiet_history) / sizeof(int16_t); ++i)
            entry[i] = static_cast<int16_t>(entry[i] * TUNE_HISTORY_AGE / 100);
    }
    pawn_index.fill(0);
    move_count_stack.fill(0);
    history_stack.fill(0);
    reduction_stack.fill(0);
    cutoff_count.fill(0);
    tt_pv_stack.fill(false);
    singular_reply.fill(0);
    root_delta = 1;
    quiescence_entry = false;
    qs_depth = 0;
    cutoff_move.fill(0);
    null_threat.fill(null_sq);

    follow_pv_flag = false;
    nmpMinPly = 0;

    nodes = 0;
    check_counter = NODE_COUNTER_BATCH;

    thread_id = 0;
    root_depth = 0;
    final_depth = 0;
    final_score = 0;
    final_bound = BOUND_NONE;
    root_moves.clear();
    iteration_root_moves.clear();
    root_move_nodes.clear();
}

void ThreadData::recordRootMove(int move, int bound) {
    RootMove* entry = nullptr;
    for (RootMove& rootMove : iteration_root_moves) {
        if (rootMove.move == move) {
            entry = &rootMove;
            break;
        }
    }

    if (entry == nullptr) {
        iteration_root_moves.emplace_back();
        entry = &iteration_root_moves.back();
        entry->move = move;
    }

    entry->bound = bound;
    entry->completed = true;
}

void ThreadData::addRootNodes(int move, long long nodes) {
    for (std::pair<int, long long>& entry : root_move_nodes) {
        if (entry.first == move) {
            entry.second += nodes;
            return;
        }
    }

    root_move_nodes.emplace_back(move, nodes);
}

long long ThreadData::rootNodes(int move) const {
    for (const std::pair<int, long long>& entry : root_move_nodes) {
        if (entry.first == move)
            return entry.second;
    }

    return 0;
}

static int legal_fallback_move(thrawn::Position* rootPos) {
    MoveList moves;
    generate_moves(rootPos, all_moves, moves);
    for (int move : moves) {
        thrawn::Position scratch(*rootPos);
        scratch.ply++;
        scratch.repetition_index++;
        scratch.repetition_table[scratch.repetition_index] = scratch.zobristKey;

        if (make_move(&scratch, move, all_moves, scratch.ply))
            return move;
    }

    return 0;
}

static void print_result_info(const SearchResult& result) {
    if (!result.has_move)
        return;

    const std::int64_t currentTime = timeMan.elapsed();
    const std::uint64_t nodes = total_nodes.load(std::memory_order_relaxed);
    std::cout << "info depth " << result.depth
              << " nodes " << nodes
              << " nps " << (currentTime > 0
                    ? nodes * 1000 / static_cast<std::uint64_t>(currentTime)
                    : nodes)
              << " hashfull " << tt->hashfull()
              << " time " << currentTime
              << " score ";

    if (result.score >= mateScore || result.score <= -mateScore) {
        std::cout << "mate " << uci_mate_score(result.score);
    } else {
        std::cout << "cp " << result.score;
    }

    if (result.pv_length > 0) {
        std::cout << " pv ";
        for (int i = 0; i < result.pv_length; i++) {
            print_move(result.pv[i]);
            std::cout << " ";
        }
    } else {
        std::cout << " pv (none)";
    }

    std::cout << "\n";
    std::cout.flush();
}

// One "info depth ..." line for the main thread. `bound` is BOUND_EXACT for a
// completed iteration, or BOUND_LOWER/BOUND_UPPER for an aspiration fail, which
// UCI reports as lowerbound/upperbound. Printing the failing iterations too is
// what keeps the last PV the GUI saw in sync with the move we finally play: a
// fail-high leaves a new root PV behind, and if the clock then cuts the
// re-search short that PV is what `bestmove` comes from.
static void print_iteration_info(ThreadData* td, int depth, int score, int bound)
{
    const std::int64_t currentTime = timeMan.elapsed();
    const std::uint64_t reportedNodes =
        total_nodes.load(std::memory_order_relaxed) +
        static_cast<std::uint64_t>(td->nodes & (NODE_COUNTER_BATCH - 1));

    std::cout << "info depth " << depth
              << " nodes " << reportedNodes
              << " nps " << (currentTime > 0
                    ? reportedNodes * 1000 / static_cast<std::uint64_t>(currentTime)
                    : reportedNodes)
              << " hashfull " << tt->hashfull()
              << " time " << currentTime;

    // Determine whether to report a mate score or a centipawn score
    if (score >= mateScore || score <= -mateScore)
        std::cout << " score mate " << uci_mate_score(score);
    else
        std::cout << " score cp " << score;

    if (bound == BOUND_LOWER)
        std::cout << " lowerbound";
    else if (bound == BOUND_UPPER)
        std::cout << " upperbound";

    if (td->pv_length[0] > 0)
    {
        std::cout << " pv ";
        for (int i = 0; i < td->pv_length[0]; i++)
        {
            print_move(td->pv_table[0][i]);
            std::cout << " ";
        }
    }
    else
    {
        std::cout << " pv (none)";
    }

    std::cout << "\n";
    std::cout.flush();
}

void smp_worker_thread_func(thrawn::Position* pos, int threadID, int maxDepth)
{
    ThreadData* td = &threadDatas[threadID];
    td->thread_id = threadID;
    int alpha = -SEARCH_INFINITY;
    int beta  =  SEARCH_INFINITY;
    int score = 0;

    // Time management state. Main thread only: it is the only one that polls the
    // clock, so it is the only one that decides when to stop.
    std::array<int, MAX_DEPTH + 1> iteration_scores{};
    int best_move_stability = 0;
    int mate_stability = 0;
    int previous_best_move = 0;
    int average_score = 0;
    td->optimism = {0, 0};

    // Perform iterative deepening from depth 1 to maxDepth
    for (int curr_depth = 1; curr_depth <= maxDepth; curr_depth++)
    {
        if (stopped.load(std::memory_order_relaxed) == 1)
            break;
        
        td->follow_pv_flag = true;
        td->root_depth = curr_depth;
        if (SwOptimism && curr_depth > 4) {
            const int lean = 60 * td->final_score / (std::abs(td->final_score) + 120);
            td->optimism[pos->colour_to_move] = lean;
            td->optimism[pos->colour_to_move ^ 1] = -lean;
        }

        // For configured aspiration depths, derive the window from the previous score.
        const int threadCycle = std::max(1, SEARCH_ASPIRATION_THREAD_CYCLE);
        int delta = SEARCH_ASPIRATION_WINDOW_SIZE +
                    (threadID % threadCycle) * SEARCH_ASPIRATION_THREAD_DELTA +
                    (SwAspScore ? std::min(std::abs(td->final_score) / 25, 24) : 0);
        if (curr_depth >= SEARCH_ASPIRATION_WINDOW_DEPTH)
        {
            const int centre = SwAspAvg ? average_score : td->final_score;
            alpha = std::max(-mateVal, centre - delta);
            beta  = std::min(mateVal, centre + delta);
        }
        else
        {
            alpha = -SEARCH_INFINITY;
            beta  = SEARCH_INFINITY;
        }

        // Aspiration loop: adjust the window until search returns a score in (alpha, beta)
        bool completed_iteration = false;
        // A fail-high is usually confirmed without the full depth, so each one
        // shaves a ply off the re-search. A fail-low
        // restores it: that result has to be trusted at full depth.
        int searchDepth = curr_depth;
        while (true)
        {
            if(stopped.load(std::memory_order_relaxed)==1)
                break;

            // Backup the current good PV from the previous iteration.
            std::array<int, MAX_DEPTH> backup_pv = td->pv_table[0];
            int backup_pv_length = td->pv_length[0];
            td->iteration_root_moves.clear();
            
            score = negamax(pos, td, searchDepth, alpha, beta);

            if (stopped.load(std::memory_order_relaxed) == 1)
            {
                td->pv_table[0] = backup_pv;
                td->pv_length[0] = backup_pv_length;
                break;
            }
            
            // If the score falls inside the window, then we consider the search good
            if (score > alpha && score < beta)
            {
                completed_iteration = true;
                break;
            }
            
            // If the search fails low, shift the window around the returned score.
            if (score <= alpha) {
                searchDepth = curr_depth;
                beta = SwAspMid ? (alpha + beta) / 2 : alpha;
                alpha = std::max(-mateVal, score - delta);
                // Restore the previous PV since the current iteration did not complete properly
                td->pv_table[0] = backup_pv;
                td->pv_length[0] = backup_pv_length;

                if (threadID == 0 && !search_silent)
                    print_iteration_info(td, curr_depth, score, BOUND_UPPER);
            }
            // If the search fails high, keep some overlap and expand upward.
            else if (score >= beta) {
                if (std::abs(score) < mateScore)
                    searchDepth = std::max({1, searchDepth - 1,
                                            curr_depth - SEARCH_ASPIRATION_MAX_FAIL_HIGH_REDUCTION});
                alpha = std::max(alpha, beta - delta);
                beta = std::min(mateVal, score + delta);

                if (threadID == 0 && !search_silent)
                    print_iteration_info(td, curr_depth, score, BOUND_LOWER);
            }

            // Widening cannot go any further: `alpha` is pinned at its clamp, so
            // `beta = alpha` above has collapsed the window to zero width, and a
            // zero-width window can only fail low again - the loop would spin
            // until `delta` overflowed. Unreachable while the window still has
            // room, so the normal re-search shape above is untouched.
            if (alpha >= beta || score <= -mateVal)
            {
                alpha = -SEARCH_INFINITY;
                beta  = SEARCH_INFINITY;
            }

            // Widen for the next pass. Capped so the growth cannot overflow.
            delta = std::min(SEARCH_INFINITY, delta + delta * TUNE_ASPIRATION_GROWTH / 3000);
        }

        if (!completed_iteration)
            break;

        td->final_depth = curr_depth;
        td->final_score = score;
        average_score = curr_depth == 1 || std::abs(score) >= mateScore || std::abs(average_score) >= mateScore
                            ? score : (score + average_score) / 2;
        td->root_moves = td->iteration_root_moves;
        td->final_bound = BOUND_NONE;

        if (td->pv_length[0] > 0) {
            const int pvMove = td->pv_table[0][0];
            for (const RootMove& rootMove : td->root_moves) {
                if (rootMove.completed && rootMove.move == pvMove) {
                    td->final_bound = rootMove.bound;
                    break;
                }
            }

            if (td->final_bound == BOUND_NONE)
                td->final_bound = BOUND_EXACT;
        }
        
        if (threadID == 0 && !search_silent)
            print_iteration_info(td, curr_depth, score, BOUND_EXACT);

        if (threadID != 0)
            continue;

        // Releases the hard-bound abort: there is now a searched move to hand
        // back. Relaxed is enough, communicate() runs on this same thread.
        main_completed_depth.store(curr_depth, std::memory_order_relaxed);

        const int bestMove = td->pv_length[0] > 0 ? td->pv_table[0][0] : 0;
        best_move_stability = (bestMove != 0 && bestMove == previous_best_move)
                                  ? std::min(TM_STABILITY_MAX, best_move_stability + 1)
                                  : 0;
        previous_best_move = bestMove;
        iteration_scores[curr_depth] = score;

        // Soft node budget: enough has been spent, do not start another iteration.
        if (search_soft_nodes != 0 &&
            static_cast<std::uint64_t>(td->nodes) >= search_soft_nodes)
            break;

        // Everything below stops the search early, so it needs a budget to
        // save: `go depth` / `movetime` / `infinite` run to their stated limit.
        if (!timeMan.useSoft)
            continue;

        // A mate that survives a few iterations will not improve. Only our own:
        // when being mated, searching on can still find a longer defence.
        const bool winningMate = score >= mateScore;
        mate_stability = winningMate ? mate_stability + 1 : 0;
        if (mate_stability >= TM_MATE_STABILITY)
            break;

        // Below TM_MIN_DEPTH the trend terms have nothing to read.
        if (curr_depth < TM_MIN_DEPTH)
            continue;

        const int trendDepth = curr_depth - TM_SCORE_TREND_PLIES;
        const int recentDiff = trendDepth >= 1 ? iteration_scores[trendDepth] - score : 0;
        const bool prevKnown = previous_root_score != TM_SCORE_UNKNOWN;
        const int prevDiff = prevKnown ? previous_root_score - score : 0;

        const double scale = tm_soft_scale(best_move_stability, recentDiff, prevDiff,
                                           prevKnown, td->rootNodes(bestMove),
                                           td->nodes, winningMate);

        if (timeMan.soft_expired(scale))
            break;
    }

    // Lazy SMP: only the master thread is gated on the requested search depth. Once
    // the master has completed maxDepth, signal all helper threads to stop so
    // they abort their in-progress iteration instead of independently grinding
    // to maxDepth and gating the join on the slowest straggler.
    if (threadID == 0)
        stopped.store(1, std::memory_order_relaxed);
}

void search_position_threaded(thrawn::Position* rootPos, int maxDepth, int numThreads)
{
    // Reset stop flags and counters.
    total_nodes.store(0, std::memory_order_relaxed);
    stopped.store(0, std::memory_order_relaxed);
    main_completed_depth.store(0, std::memory_order_relaxed);

    // With a clock, `start` was stamped when `go` was parsed and stays there.
    // Without one, anchor it now for the elapsed/nps fields.
    if (!timeMan.timeset)
        timeMan.start = get_time_ms();

    tt->incrementAge();

    if (numThreads < 1)
        numThreads = 1;
    if (numThreads > MAX_THREADS)
        numThreads = MAX_THREADS;
    
    for(int i=0;i<numThreads;i++)
    {
        threadDatas[i].resetThreadData();
    }

    const std::size_t threadCount = static_cast<std::size_t>(numThreads);
    searchPositions.resize(threadCount);
    for (auto& position : searchPositions) {
        if (!position)
            position = std::make_unique<thrawn::Position>();
        *position = *rootPos;
    }

    if (numThreads == 1) {
        smp_worker_thread_func(searchPositions[0].get(), 0, maxDepth);
    }
    else {
#if defined(_WIN32)
    std::vector<std::thread> workerPool;
    workerPool.reserve(numThreads);
    for (int i = 0; i < numThreads; i++) {
        workerPool.emplace_back(smp_worker_thread_func, searchPositions[i].get(), i, maxDepth);
    }

    for (int i = 0; i < numThreads; i++)
    {
        workerPool[i].join();
    }
#else
        std::vector<pthread_t> workerPool(static_cast<std::size_t>(numThreads));
        std::vector<SearchThreadContext> contexts(static_cast<std::size_t>(numThreads));
        int startedThreads = 0;

        for (int i = 0; i < numThreads; i++) {
            contexts[i] = {searchPositions[i].get(), i, maxDepth};
            if (!start_search_thread(workerPool[i], contexts[i])) {
                stopped.store(1, std::memory_order_relaxed);
                break;
            }
            ++startedThreads;
        }

        for (int i = 0; i < startedThreads; i++) {
            pthread_join(workerPool[i], nullptr);
        }
#endif
    }
    
    total_nodes.store(exact_node_total(numThreads), std::memory_order_relaxed);

    // After all threads have finished, select the best result.
    SearchResult result = select_best_thread(threadDatas, numThreads);
    int bestMove = result.move;
    if (!result.has_move)
        bestMove = legal_fallback_move(rootPos);

    // Baseline for the next search's score trend. From the selected result, not
    // thread 0, so it describes the move actually played. Guarded so a bench or
    // fixed-depth run cannot overwrite a real game's trend.
    if (timeMan.useSoft && result.has_move)
        previous_root_score = result.score;
    if (result.has_move && result.thread_id != 0) {
        std::cout << "info string thread " << result.thread_id
                  << " selected by Lazy SMP vote\n";
        print_result_info(result);
    }
    
    std::cout << "bestmove ";
    if (bestMove != 0)
        print_move(bestMove);
    else
        std::cout << "0000";
    std::cout << "\n";
    std::cout.flush();
}

SearchResult select_best_thread(ThreadData threadDatas[], int numThreads) {
    struct MoveVote {
        int move = 0;
        long long votes = 0;
        int best_score = -SEARCH_INFINITY;
        int best_depth = 0;
        int thread_id = 0;
        int pv_length = 0;
        std::array<int, MAX_DEPTH> pv{};
    };

    SearchResult result;
    std::vector<MoveVote> moveVotes;
    int worstScore = SEARCH_INFINITY;
    bool foundCandidate = false;
    bool exactResultAvailable = false;

    for (int i = 0; i < numThreads; i++) {
        if (threadDatas[i].final_depth <= 0 || threadDatas[i].pv_length[0] <= 0 ||
            threadDatas[i].pv_table[0][0] == 0)
            continue;

        if (threadDatas[i].final_bound == BOUND_EXACT)
            exactResultAvailable = true;
    }

    for (int i = 0; i < numThreads; i++) {
        if (threadDatas[i].final_depth <= 0 || threadDatas[i].pv_length[0] <= 0 ||
            threadDatas[i].pv_table[0][0] == 0)
            continue;

        if (exactResultAvailable && threadDatas[i].final_bound != BOUND_EXACT)
            continue;

        worstScore = std::min(worstScore, threadDatas[i].final_score);
        foundCandidate = true;
    }

    if (foundCandidate) {
        for (int i = 0; i < numThreads; i++) {
            if (threadDatas[i].final_depth <= 0 || threadDatas[i].pv_length[0] <= 0)
                continue;

            const int move = threadDatas[i].pv_table[0][0];
            if (move == 0)
                continue;

            if (exactResultAvailable && threadDatas[i].final_bound != BOUND_EXACT)
                continue;

            MoveVote* vote = nullptr;
            for (MoveVote& existing : moveVotes) {
                if (existing.move == move) {
                    vote = &existing;
                    break;
                }
            }

            if (vote == nullptr) {
                moveVotes.emplace_back();
                vote = &moveVotes.back();
                vote->move = move;
                vote->pv.fill(0);
            }

            const int scoreGap = std::max(1,
                                          threadDatas[i].final_score - worstScore +
                                              SEARCH_SMP_VOTE_SCORE_OFFSET);
            vote->votes += static_cast<long long>(std::max(1, threadDatas[i].final_depth)) * scoreGap;

            if (threadDatas[i].final_depth > vote->best_depth ||
                (threadDatas[i].final_depth == vote->best_depth &&
                 threadDatas[i].final_score > vote->best_score)) {
                vote->best_score = threadDatas[i].final_score;
                vote->best_depth = threadDatas[i].final_depth;
                vote->thread_id = i;
                vote->pv_length = threadDatas[i].pv_length[0];
                vote->pv = threadDatas[i].pv_table[0];
            }
        }

        const MoveVote* bestVote = nullptr;
        for (const MoveVote& vote : moveVotes) {
            if (bestVote == nullptr ||
                vote.votes > bestVote->votes ||
                (vote.votes == bestVote->votes && vote.best_depth > bestVote->best_depth) ||
                (vote.votes == bestVote->votes && vote.best_depth == bestVote->best_depth &&
                 vote.best_score > bestVote->best_score)) {
                bestVote = &vote;
            }
        }

        if (bestVote != nullptr) {
            result.thread = &threadDatas[bestVote->thread_id];
            result.thread_id = bestVote->thread_id;
            result.move = bestVote->move;
            result.score = bestVote->best_score;
            result.depth = bestVote->best_depth;
            result.pv_length = bestVote->pv_length;
            result.pv = bestVote->pv;
            result.has_move = true;
            return result;
        }
    }

    for (int i = 0; i < numThreads; i++) {
        if (threadDatas[i].final_depth <= 0 || threadDatas[i].pv_length[0] <= 0)
            continue;

        if (exactResultAvailable && threadDatas[i].final_bound != BOUND_EXACT)
            continue;

        if (!result.has_move ||
            threadDatas[i].final_depth > result.depth ||
            (threadDatas[i].final_depth == result.depth && threadDatas[i].final_score > result.score)) {
            result.thread = &threadDatas[i];
            result.thread_id = i;
            result.move = threadDatas[i].pv_table[0][0];
            result.score = threadDatas[i].final_score;
            result.depth = threadDatas[i].final_depth;
            result.pv_length = threadDatas[i].pv_length[0];
            result.pv = threadDatas[i].pv_table[0];
            result.has_move = result.move != 0;
        }
    }

    return result;
}
