#include "search.h"
#include "tune.h"
#include "evaluation.h"
#include "move_generator.h"
#include "move_helpers.h"
#include "zobrist_hashing.h"
#include "transposition_table.h"
#include "bitboard.h"
#include "nnue.h"
#include "uci.h" // for 'stopped' and 'communicate()'
#include "globals.h"
#include "constants.h"
#include "switches.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <initializer_list>
#include <type_traits>

std::atomic<uint64_t> total_nodes(0);
void (*static_eval_observer)(thrawn::Position* pos, int value) = nullptr;

namespace {

bool is_quiet_move(int move) {
    return !get_is_capture_move(move) && !get_promoted_piece(move);
}

bool is_mate_score(int score) {
    return score <= -mateScore || score >= mateScore;
}

using LmrTable = std::array<std::array<int8_t, SEARCH_LMR_TABLE_MOVES>, MAX_DEPTH + 1>;

// floor(base + log(depth) * log(move) / divisor), the reduction curve every
// modern engine uses.
LmrTable build_lmr_table() {
    LmrTable table{};
    for (int depth = 1; depth <= MAX_DEPTH; ++depth) {
        for (int move = 1; move < SEARCH_LMR_TABLE_MOVES; ++move) {
            const double reduction = SEARCH_LMR_TABLE_BASE +
                                     std::log(static_cast<double>(depth)) *
                                     std::log(static_cast<double>(move)) /
                                     SEARCH_LMR_TABLE_DIVISOR;
            table[depth][move] = static_cast<int8_t>(reduction);
        }
    }
    return table;
}

#ifdef THRAWN_TUNE
// A tuning build rebuilds the table when a tunable is set, which happens
// between searches only.
LmrTable lmr_table = build_lmr_table();
#else
// Const and filled before main(), so every search thread reads it race-free.
const LmrTable lmr_table = build_lmr_table();
#endif

// The same curve in 1024ths of a ply, so a node's adjustments add up before the
// one truncation at the end.
using LmrFineTable = std::array<std::array<int16_t, SEARCH_LMR_TABLE_MOVES>, MAX_DEPTH + 1>;
LmrFineTable build_lmr_fine_table() {
    LmrFineTable table{};
    for (int depth = 1; depth <= MAX_DEPTH; ++depth)
        for (int move = 1; move < SEARCH_LMR_TABLE_MOVES; ++move)
            table[depth][move] = static_cast<int16_t>(
                1024 * (SEARCH_LMR_TABLE_BASE + std::log(static_cast<double>(depth)) *
                                                    std::log(static_cast<double>(move)) /
                                                    SEARCH_LMR_TABLE_DIVISOR));
    return table;
}
LmrFineTable lmr_fine_table = build_lmr_fine_table();

int lmr_table_reduction(int depth, int move_number) {
    const int d = std::clamp(depth, 0, MAX_DEPTH);
    const int m = std::clamp(move_number, 0, SEARCH_LMR_TABLE_MOVES - 1);
    return lmr_table[d][m];
}

// 1000 times the natural logarithm.
const std::array<int, 257> kLog1000 = [] {
    std::array<int, 257> table{};
    for (int i = 1; i < 257; ++i)
        table[i] = static_cast<int>(std::lround(1000 * std::log(i)));
    return table;
}();

// The log-odds, in thousandths, that a quiet move fails high after every move
// before it has failed low: the part that all quiet moves of the node share.
// All weights come from a fit to a few million searched moves.
int node_odds(int evalMargin, int trend, bool improving, bool opponentWorsening, bool ttCapture) {
    evalMargin = std::clamp(evalMargin, -400, 400);
    return -2918 + evalMargin * (evalMargin < 0 ? 1063 : 681) / 100 + std::clamp(trend, -200, 200) * 139 / 100 +
           701 * improving + 207 * opponentWorsening - 303 * ttCapture;
}

// The same for captures.
int node_capture_odds(int evalMargin, int trend, bool improving, bool opponentWorsening, bool ttMove, bool ttCapture,
                      int depth) {
    evalMargin = std::clamp(evalMargin, -600, 400);
    return -1797 + evalMargin * (evalMargin < 0 ? 680 : 279) / 100 + std::clamp(trend, -200, 200) * 78 / 100 +
           302 * improving - 156 * opponentWorsening - 1489 * ttMove + 442 * ttCapture -
           151 * kLog1000[std::min(depth, 256)] / 1000 + TUNE_ODDS_CAP;
}

// What a node looks like before any of its moves is tried.
struct StaticSigns {
    int depth;
    bool improving, opponentWorsening, cutNode, previousQuiet, ttMove, ttCapture, ttUpper, ttLower;
    int correction, priorReduction, previousCount, trend, swing, staticAbove;
};

// The log-odds, in thousandths, that a search of the node fails high, from the
// evaluation's distance to beta and those signs. Fitted to two million nodes.
int static_odds(int margin, const StaticSigns& s) {
    const int size = std::min(std::abs(margin), 1000);
    const int root = static_cast<int>(100.0f * std::sqrt(static_cast<float>(size)));
    const int logDepth = kLog1000[std::min(s.depth, 256)];
    const int logCount = kLog1000[std::clamp(s.previousCount, 1, 200)];
    const int correction = std::min(s.correction, 300);
    const int prior = std::min(s.priorReduction, 6);
    const int trend = std::clamp(s.trend, -200, 200);
    const int swing = std::clamp(s.swing, -300, 300);
    const int above = std::clamp(s.staticAbove, -300, 300);
    if (margin >= 0)
        return -1297 + size * 102 / 100 - size * 250 / (100 * s.depth) + root * 2218 / 1000 + 344 * logDepth / 1000 -
               67 * s.opponentWorsening + 304 * correction / 100 + 748 * s.cutNode + 269 * prior +
               358 * logCount / 1000 + 138 * s.previousQuiet + 179 * s.ttMove + 670 * s.ttCapture -
               1691 * s.ttUpper + 35 * s.ttLower + 338 * trend / 100 - 166 * swing / 100 + 178 * above / 100;
    return -99 + size * 69 / 100 + size * 212 / (100 * s.depth) - root * 1796 / 1000 + 219 * logDepth / 1000 +
           264 * s.improving - 116 * s.opponentWorsening + 514 * correction / 100 + 373 * s.cutNode + 51 * prior +
           754 * logCount / 1000 + 143 * s.previousQuiet - 246 * s.ttMove + 576 * s.ttCapture - 1309 * s.ttUpper +
           117 * s.ttLower + 117 * trend / 100 - 158 * swing / 100 + 114 * above / 100;
}

// How much surer the evaluation has to be the deeper the node is.
constexpr std::array<int, 12> kOddsByDepth = {0, 0, 800, 2370, 4020, 5160, 6110, 6780, 7320, 7770, 8160, 8630};

// The part of a quiescence capture's odds that all captures of the node share.
int node_quiescence_odds(int gap, bool ttMove, bool ttPv, int ttFlag, bool ttHit, int pieces, bool previousQuiet) {
    gap = std::clamp(gap, 0, 1500);
    return -2620 + 429 * gap / 100 - static_cast<int>(88.0f * std::sqrt(static_cast<float>(gap))) - 1426 * ttMove -
           182 * ttPv - 200 * (ttFlag == BOUND_UPPER) + 339 * !ttHit + 17 * pieces + 494 * previousQuiet;
}

int exchange_odds(int see) {
    return see < 0 ? std::max(see, -900) * 454 / 100 - 510 : 0;
}

int lmr_fine_reduction(int depth, int move_number) {
    const int d = std::clamp(depth, 0, MAX_DEPTH);
    const int m = std::clamp(move_number, 0, SEARCH_LMR_TABLE_MOVES - 1);
    return lmr_fine_table[d][m];
}

// Node type as the parent decided it, not as the static eval guesses it.
struct NodeContext {
    bool improving = false;
    bool opponentWorsening = false;
    bool cutNode = false;
};

// A rising trend for us, or a falling one for the opponent, is worth one depth
// step off the margin so the cutoff fires sooner.
int reverse_futility_margin(int depth, const NodeContext& context) {
    const int trend = (context.improving && !SwNoRfpImprove) + (context.opponentWorsening && !SwNoRfpWorse);
    const int step = SwRfpTight ? 66 : SEARCH_REVERSE_FUTILITY_DEPTH_MUL;
    return std::max(step * depth - step * trend * TUNE_RFP_TREND / 100,
                    SEARCH_REVERSE_FUTILITY_MIN);
}

int razor_margin(int depth) {
    return depth <= 0 ? 0 : TUNE_RAZOR_BASE + SEARCH_RAZOR_DEPTH_FACTOR * depth;
}

int null_move_reduction(int depth, int static_eval, int beta,
                        const NodeContext& context) {
    const int eval_margin = std::max(0, static_eval - beta);
    int reduction = (TUNE_NMP_BASE + depth * TUNE_NMP_DEPTH / 3) / 100 + (SwNmpDeeper ? 1 : 0);
    reduction += std::min(SEARCH_NULL_MOVE_EVAL_BONUS_MAX,
                          eval_margin / SEARCH_NULL_MOVE_EVAL_DIVISOR);
    if (context.opponentWorsening && !SwNoNmpWorsen)
        ++reduction;
    if (!context.improving && !SwNoNmpImprove)
        --reduction;
    return std::clamp(reduction, 1, std::max(1, depth - 1));
}

int futility_margin(int lmr_depth) {
    if (lmr_depth < 0) {
        lmr_depth = 0;
    }
    if (SwFutTight)
        return 110 + 105 * lmr_depth;
    return SEARCH_FUTILITY_BASE_MARGIN + SEARCH_FUTILITY_DEPTH_FACTOR * lmr_depth;
}

int late_move_pruning_count(int depth, bool improving, bool ttPv) {
    if (depth <= 0) {
        return 0;
    }
    const int count = (100 * SEARCH_LATE_MOVE_PRUNING_BASE + TUNE_LMP * depth * depth) / 100;
    return std::max(1, (improving ? count : count * TUNE_LMP_FALLING / 100) * (SwLmpTtPv && ttPv ? TUNE_LMP_TT_PV : 100) / 100);
}

int probcut_margin(const NodeContext& context) {
    return SEARCH_PROBCUT_MARGIN - SEARCH_PROBCUT_IMPROVING_MARGIN * context.improving;
}

int piece_value(int piece) {
    return PIECE_VALUES[piece % 6];
}

// The 50-move rule draws only if the side to move is not already mated: mate
// on the hundredth half-move still wins. Reached rarely enough that counting
// the legal replies is free in practice.
int fifty_move_score(thrawn::Position* pos) {
    if (pos->ply < MAX_DEPTH - 1 && side_to_move_in_check(pos) &&
        count_legal_moves(pos) == 0)
        return -mateVal + pos->ply;
    return 0;
}

void count_node(ThreadData* td) {
    td->nodes++;
    if ((td->nodes & (NODE_COUNTER_BATCH - 1)) == 0) {
        total_nodes.fetch_add(NODE_COUNTER_BATCH, std::memory_order_relaxed);
    }
}

int evaluate_static(thrawn::Position* pos, int cachedStaticEval, bool ttHit) {
    if (cachedStaticEval != no_hashmap_entry) {
        return cachedStaticEval;
    }

    const int value = evaluate(pos);
    if (static_eval_observer != nullptr)
        static_eval_observer(pos, value);
    // Without a TT entry for this position there is nothing to attach the eval
    // to, so skip the cluster walk; the node's own store carries it instead.
    if (ttHit)
        tt->storeStaticEval(pos, value);
    return value;
}

static_assert((SEARCH_CORRECTION_HISTORY_SIZE & (SEARCH_CORRECTION_HISTORY_SIZE - 1)) == 0,
              "correction history size must be a power of two");

int previous_ply_move(ThreadData* td, int ply, int pliesBack = 1);
bool is_passed_push(const thrawn::Position* pos, int move);

// The entries that correct this position's static eval, one in each table.
// Every table is keyed on a slice of the position, not on the full key: a
// correction learned in one position then applies to every position sharing
// that slice, which is the whole point.
struct CorrectionEntries {
    int16_t* pawns;
    int16_t* whitePieces;
    int16_t* blackPieces;
    int16_t* minors;
    int16_t* continuation;  // the pair of moves that led here; nullptr at the root and after a null move
    int16_t* continuation4;  // the same with the move four plies back
};

CorrectionEntries correction_entries(ThreadData* td, const thrawn::Position* pos) {
    using Keys = thrawn::StructureKeys;
    const auto index = [pos](int slice) {
        return static_cast<std::size_t>(pos->structure[slice] & (SEARCH_CORRECTION_HISTORY_SIZE - 1));
    };
    const int stm = pos->colour_to_move;
    CorrectionEntries entries{&td->correction_history[stm][index(Keys::Pawns)],
                              &td->nonpawn_correction_history[stm][white][index(Keys::WhitePieces)],
                              &td->nonpawn_correction_history[stm][black][index(Keys::BlackPieces)],
                              &td->minor_correction_history[stm][index(Keys::Minors)],
                              nullptr, nullptr};
    const int move1 = previous_ply_move(td, pos->ply, 1);
    const int move2 = previous_ply_move(td, pos->ply, 2);
    if (move1 && move2)
        entries.continuation = &td->continuation_correction_history[get_move_piece(move2)]
                                                                   [get_move_target(move2)]
                                                                   [get_move_piece(move1)]
                                                                   [get_move_target(move1)];
    if (SwCorrCont4) {
        const int move4 = previous_ply_move(td, pos->ply, 4);
        if (move1 && move4)
            entries.continuation4 = &td->continuation4_correction_history[get_move_piece(move4)]
                                                                         [get_move_target(move4)]
                                                                         [get_move_piece(move1)]
                                                                         [get_move_target(move1)];
    }
    return entries;
}

// Starts loading the entries of a position the search is about to enter: they
// are spread over tables that do not fit in the caches.
void prefetch_corrections(ThreadData* td, thrawn::Position* pos) {
    nnue_prefetch_eval(pos);
#if defined(__GNUC__) || defined(__clang__)
    const CorrectionEntries entries = correction_entries(td, pos);
    __builtin_prefetch(entries.pawns);
    __builtin_prefetch(entries.whitePieces);
    __builtin_prefetch(entries.blackPieces);
    __builtin_prefetch(entries.minors);
    if (entries.continuation)
        __builtin_prefetch(entries.continuation);
    if (entries.continuation4)
        __builtin_prefetch(entries.continuation4);
#else
    (void)td;
    (void)pos;
#endif
}

// The correction for the set of own pieces under attack; the threats of this ply are known.
int16_t& threat_correction_entry(ThreadData* td, const thrawn::Position* pos) {
    const uint64_t hit = td->threats[pos->ply].all & pos->occupancies[pos->colour_to_move];
    return td->threat_correction_history[pos->colour_to_move][(hit * 0x9E3779B97F4A7C15ULL) >> 50];
}

// The correction for the material on the board.
int16_t& material_correction_entry(ThreadData* td, const thrawn::Position* pos) {
    uint64_t key = 0;
    for (const int piece : {P, N, B, R, Q, p, n, b, r, q})
        key = key << 4 | static_cast<uint64_t>(count_bits(pos->piece_bitboards[piece]) & 15);
    return td->material_correction_history[pos->colour_to_move][((key + 1) * 0x9E3779B97F4A7C15ULL) >> 50];
}

int correction_value(ThreadData* td, const thrawn::Position* pos) {
    const CorrectionEntries entries = correction_entries(td, pos);
    int weighted = SEARCH_CORRECTION_HISTORY_WEIGHT * *entries.pawns +
                   SEARCH_NONPAWN_CORRECTION_WEIGHT * (*entries.whitePieces + *entries.blackPieces) +
                   SEARCH_MINOR_CORRECTION_WEIGHT * *entries.minors;
    if (entries.continuation)
        weighted += SEARCH_CONT_CORRECTION_WEIGHT * *entries.continuation;
    if (entries.continuation4)
        weighted += TUNE_CORR_CONT4 * *entries.continuation4;
    if (SwCorrThreat)
        weighted += SEARCH_MINOR_CORRECTION_WEIGHT * threat_correction_entry(td, pos);
    if (SwCorrMat)
        weighted += SEARCH_MINOR_CORRECTION_WEIGHT * material_correction_entry(td, pos);
    return weighted / 512;
}

// The raw eval is what the TT holds; the 50-move counter is not part of the
// key, so damping is applied here, after the table.
int corrected_static_eval(const thrawn::Position* pos, int rawStaticEval, int correction) {
    const int damped = rawStaticEval * (SEARCH_FIFTY_MOVE_DAMPING_DIVISOR - pos->fifty_move) /
                       SEARCH_FIFTY_MOVE_DAMPING_DIVISOR;
    return std::clamp(damped + correction, -mateScore + MAX_DEPTH,
                      mateScore - MAX_DEPTH);
}

// A repetition scores a hair either side of zero, keyed off the node count, so
// the search does not see every drawing line as exactly equal and walk into
// one blindly.
int draw_score(const ThreadData* td) {
    return 1 - static_cast<int>(td->nodes & 2);
}

NodeContext make_node_context(ThreadData* td, int ply, int staticEval, bool cutNode) {
    NodeContext context;
    context.cutNode = cutNode;
    if (staticEval == no_hashmap_entry) {
        return context;
    }

    if (ply >= 2 && td->static_eval_stack[ply - 2] != no_hashmap_entry) {
        context.improving = staticEval > td->static_eval_stack[ply - 2] + TUNE_IMPROVING;
    } else if (ply >= 4 && td->static_eval_stack[ply - 4] != no_hashmap_entry) {
        context.improving = staticEval > td->static_eval_stack[ply - 4] + TUNE_IMPROVING;
    }

    if (ply >= 1 && td->static_eval_stack[ply - 1] != no_hashmap_entry) {
        context.opponentWorsening = staticEval > -td->static_eval_stack[ply - 1] + TUNE_WORSENING;
    }

    return context;
}

void update_correction_history(ThreadData* td, thrawn::Position* pos, int staticEval,
                               int score, int depth, int bound) {
    if (staticEval == no_hashmap_entry || is_mate_score(score)) {
        return;
    }
    // A draw by repetition says nothing about the evaluation.
    if (SwCorrNoDraw && std::abs(score) <= 1)
        return;

    const bool usefulBound =
        bound == BOUND_EXACT ||
        (bound == BOUND_LOWER && score > staticEval) ||
        (bound == BOUND_UPPER && score < staticEval);
    if (!usefulBound) {
        return;
    }

    const int bonus = std::clamp((score - staticEval) * depth * TUNE_CORR_RATE /
                                     (100 * SEARCH_CORRECTION_HISTORY_DEPTH_DIVISOR),
                                 -TUNE_CORR_CLAMP, TUNE_CORR_CLAMP);
    auto update = [bonus](int16_t& entry) {
        int value = entry;
        value += bonus - value * std::abs(bonus) / SEARCH_CORRECTION_HISTORY_MAX;
        entry = static_cast<int16_t>(
            std::clamp(value, -SEARCH_CORRECTION_HISTORY_MAX, SEARCH_CORRECTION_HISTORY_MAX));
    };

    const CorrectionEntries entries = correction_entries(td, pos);
    update(*entries.pawns);
    update(*entries.whitePieces);
    update(*entries.blackPieces);
    update(*entries.minors);
    if (entries.continuation)
        update(*entries.continuation);
    if (entries.continuation4)
        update(*entries.continuation4);
    if (SwCorrThreat)
        update(threat_correction_entry(td, pos));
    if (SwCorrMat)
        update(material_correction_entry(td, pos));
}

bool is_slider_piece(int piece) {
    const int type = piece % 6;
    return type == BISHOP || type == ROOK || type == QUEEN;
}

bool move_gives_check(thrawn::Position* pos, int move) {
    const int side = pos->colour_to_move;
    const int source = get_move_source(move);
    const int target = get_move_target(move);
    const int piece = get_move_piece(move);
    const int promoted = get_promoted_piece(move);
    const int checking_piece = promoted ? promoted : piece;
    const uint64_t enemy_king = pos->piece_bitboards[side == white ? k : K];
    if (!enemy_king) {
        return false;
    }

    const int king_square = get_lsb_index(enemy_king);
    const uint64_t source_bb = square_bb(source);
    const uint64_t target_bb = square_bb(target);

    uint64_t occupancy_after = pos->occupancies[both];
    occupancy_after &= ~source_bb;
    if (get_is_move_enpassant(move)) {
        const int captured_square = side == white ? target + 8 : target - 8;
        occupancy_after &= ~square_bb(captured_square);
    }
    occupancy_after |= target_bb;

    switch (checking_piece % 6) {
        case PAWN:
            if (pos->pawn_attacks[side][target] & enemy_king)
                return true;
            break;
        case KNIGHT:
            if (pos->knight_attacks[target] & enemy_king)
                return true;
            break;
        case BISHOP:
            if (get_bishop_attacks(pos, target, occupancy_after) & enemy_king)
                return true;
            break;
        case ROOK:
            if (get_rook_attacks(pos, target, occupancy_after) & enemy_king)
                return true;
            break;
        case QUEEN:
            if (get_queen_attacks(pos, target, occupancy_after) & enemy_king)
                return true;
            break;
        default:
            if (pos->king_attacks[target] & enemy_king)
                return true;
            break;
    }

    uint64_t diagonal_sliders = side == white
        ? (pos->piece_bitboards[B] | pos->piece_bitboards[Q])
        : (pos->piece_bitboards[b] | pos->piece_bitboards[q]);
    uint64_t orthogonal_sliders = side == white
        ? (pos->piece_bitboards[R] | pos->piece_bitboards[Q])
        : (pos->piece_bitboards[r] | pos->piece_bitboards[q]);

    if (is_slider_piece(piece)) {
        diagonal_sliders &= ~source_bb;
        orthogonal_sliders &= ~source_bb;
    }

    switch (checking_piece % 6) {
        case BISHOP:
            diagonal_sliders |= target_bb;
            break;
        case ROOK:
            orthogonal_sliders |= target_bb;
            break;
        case QUEEN:
            diagonal_sliders |= target_bb;
            orthogonal_sliders |= target_bb;
            break;
        default:
            break;
    }

    return (get_bishop_attacks(pos, king_square, occupancy_after) & diagonal_sliders) ||
           (get_rook_attacks(pos, king_square, occupancy_after) & orthogonal_sliders);
}

int captured_piece(thrawn::Position* pos, int move) {
    if (!get_is_capture_move(move)) {
        return -1;
    }

    if (get_is_move_enpassant(move)) {
        return pos->colour_to_move == white ? p : P;
    }

    // The victim of a non-en-passant capture is the occupant of the target
    // square, which the mailbox holds in O(1).
    return pos->mailbox[get_move_target(move)];
}

int promotion_gain(int move) {
    const int promoted = get_promoted_piece(move);
    if (!promoted) {
        return 0;
    }

    return piece_value(promoted) - piece_value(get_move_piece(move));
}

int qsearch_move_gain_upper_bound(thrawn::Position* pos, int move) {
    const int victim = captured_piece(pos, move);
    return (victim == -1 ? 0 : piece_value(victim)) + promotion_gain(move);
}

uint64_t side_pieces(thrawn::Position* pos, int side, int white_piece, int black_piece) {
    return pos->piece_bitboards[side == white ? white_piece : black_piece];
}

int least_valuable_attacker(thrawn::Position* pos, int target, int side,
                            uint64_t occupancy, uint64_t usable, int& from)
{
    uint64_t attackers = (side == white ? pos->pawn_attacks[black][target]
                                        : pos->pawn_attacks[white][target]) &
                         side_pieces(pos, side, P, p) & usable;
    if (attackers) {
        from = get_lsb_index(attackers);
        return side == white ? P : p;
    }

    attackers = pos->knight_attacks[target] &
                side_pieces(pos, side, N, n) & usable;
    if (attackers) {
        from = get_lsb_index(attackers);
        return side == white ? N : n;
    }

    const uint64_t bishopAttacks = get_bishop_attacks(pos, target, occupancy);
    attackers = bishopAttacks & side_pieces(pos, side, B, b) & usable;
    if (attackers) {
        from = get_lsb_index(attackers);
        return side == white ? B : b;
    }

    const uint64_t rookAttacks = get_rook_attacks(pos, target, occupancy);
    attackers = rookAttacks & side_pieces(pos, side, R, r) & usable;
    if (attackers) {
        from = get_lsb_index(attackers);
        return side == white ? R : r;
    }

    // get_queen_attacks(target, occ) == bishop|rook attacks; reuse the sets
    // already computed above instead of issuing two more slider-table lookups.
    attackers = (bishopAttacks | rookAttacks) & side_pieces(pos, side, Q, q) & usable;
    if (attackers) {
        from = get_lsb_index(attackers);
        return side == white ? Q : q;
    }

    attackers = pos->king_attacks[target] &
                side_pieces(pos, side, K, k) & usable;
    if (attackers) {
        from = get_lsb_index(attackers);
        return side == white ? K : k;
    }

    from = null_sq;
    return -1;
}

// The pieces of each side that shield their own king, and the sliders they shield it from.
struct PinInfo {
    uint64_t key = 0ULL;
    uint64_t pinned[2] = {0ULL, 0ULL};
    uint64_t pinners[2] = {0ULL, 0ULL};
};

const PinInfo& pin_info(thrawn::Position* pos) {
    thread_local PinInfo info;
    if (info.key == pos->zobristKey)
        return info;
    info.key = pos->zobristKey;
    const uint64_t occupancy = pos->occupancies[both];
    for (const int side : {static_cast<int>(white), static_cast<int>(black)}) {
        info.pinned[side] = info.pinners[side] = 0ULL;
        const uint64_t king = pos->piece_bitboards[side == white ? K : k];
        if (!king)
            continue;
        const int square = get_lsb_index(king);
        const uint64_t enemies = pos->occupancies[side ^ 1];
        const int enemy = side ^ 1;
        const uint64_t queens = side_pieces(pos, enemy, Q, q);
        uint64_t snipers = (get_bishop_attacks(pos, square, enemies) & (side_pieces(pos, enemy, B, b) | queens)) |
                           (get_rook_attacks(pos, square, enemies) & (side_pieces(pos, enemy, R, r) | queens));
        while (snipers) {
            const int sniper = pop_lsb(snipers);
            const uint64_t blockers = pos->between_bb[square][sniper] & occupancy;
            if (blockers && !(blockers & (blockers - 1))) {
                info.pinned[side] |= blockers & pos->occupancies[side];
                info.pinners[side] |= square_bb(sniper);
            }
        }
    }
    return info;
}

int static_exchange_eval(thrawn::Position* pos, int move) {
    const int source = get_move_source(move);
    const int target = get_move_target(move);
    const int moving_piece = get_move_piece(move);
    const int victim = captured_piece(pos, move);
    const int promoted_piece = get_promoted_piece(move);

    // Uninitialized: the swap-off loop writes gains[0] then each gains[d] before
    // it is ever read, and only [0, depth] is touched. Zero-init would memset
    // 128 bytes on every SEE call, which runs per move during pruning.
    std::array<int, 32> gains;
    int depth = 0;
    gains[0] = (victim == -1 ? 0 : piece_value(victim)) + promotion_gain(move);

    uint64_t occupancy = pos->occupancies[both];
    occupancy &= ~(1ULL << source);

    if (get_is_move_enpassant(move)) {
        const int captured_square = pos->colour_to_move == white ? target + 8 : target - 8;
        occupancy &= ~(1ULL << captured_square);
        occupancy |= (1ULL << target);
    } else if (victim == -1) {
        // Quiet move: nothing is taken off the target square, the mover lands
        // on it and the swap-off loop measures who can take it back.
        occupancy |= (1ULL << target);
    }

    int side_to_move = pos->colour_to_move ^ 1;
    int captured_value = promoted_piece ? piece_value(promoted_piece) : piece_value(moving_piece);

    while (depth + 1 < static_cast<int>(gains.size())) {
        int from = null_sq;
        uint64_t usable = occupancy;
        if (SwSeePins) {
            const PinInfo& pins = pin_info(pos);
            if (pins.pinners[side_to_move] & occupancy)
                usable &= ~pins.pinned[side_to_move];
        }
        const int attacker = least_valuable_attacker(pos, target, side_to_move, occupancy, usable, from);
        if (attacker == -1) {
            break;
        }

        depth++;
        gains[depth] = captured_value - gains[depth - 1];
        occupancy &= ~(1ULL << from);
        captured_value = piece_value(attacker);
        side_to_move ^= 1;
    }

    while (depth > 0) {
        gains[depth - 1] = -std::max(-gains[depth - 1], gains[depth]);
        depth--;
    }

    return gains[0];
}

bool qsearch_delta_prune(thrawn::Position* pos, int move, int static_eval, int alpha) {
    if (is_mate_score(alpha)) {
        return false;
    }

    return static_eval + qsearch_move_gain_upper_bound(pos, move) +
           SEARCH_QSEARCH_DELTA_MARGIN <= alpha;
}

int history_bonus(int depth) {
    return std::min(SEARCH_HISTORY_BONUS_DEPTH * depth + SEARCH_HISTORY_BONUS_BIAS,
                    SEARCH_HISTORY_BONUS_MAX);
}

int history_malus(int depth) {
    return std::min(SEARCH_HISTORY_MALUS_DEPTH * depth + SEARCH_HISTORY_MALUS_BIAS,
                    SEARCH_HISTORY_MALUS_MAX);
}

template <typename Entry>
void update_history_entry(Entry& entry, int bonus) {
    const int history_max = std::max(1, SEARCH_HISTORY_MAX);
    bonus = std::clamp(bonus, -history_max, history_max);
    const int gravity = bonus >= 0 ? bonus : -bonus;
    int value = entry;
    value += bonus - value * gravity / history_max;
    entry = static_cast<Entry>(std::clamp(value, -history_max, history_max));
}

// History on the scale the fitted weights were made for, entries of up to 16384.
int scaled_history(int history) {
    return static_cast<int>(16384LL * history / std::max(1, SEARCH_HISTORY_MAX));
}

// What has followed `previousMove`, `back` plies later.
auto& continuation_table(ThreadData* td, int back, int previousMove) {
    const int kind = SwContHistKind && get_is_capture_move(previousMove) ? SEARCH_CONTINUATION_HISTORY_PLIES : 0;
    return td->continuation_history[back - 1 + kind]
                                   [get_move_piece(previousMove)]
                                   [get_move_target(previousMove)];
}

int continuation_history_score(ThreadData* td, int ply, int move) {
    int score = 0;
    for (int back = 1; back <= SEARCH_CONTINUATION_HISTORY_PLIES; ++back) {
        const int previousMove = previous_ply_move(td, ply, back);
        if (previousMove == 0) {
            continue;
        }
        const int entry = continuation_table(td, back, previousMove)[get_move_piece(move)][get_move_target(move)];
        score += back == 1 ? entry : entry * TUNE_OLDER_PLY / 100;
    }
    // Our own moves four and six plies back share the two-ply table.
    for (int back = 4; back <= 6; back += 2) {
        if (!(back == 4 ? SwCont4 : SwCont6))
            continue;
        const int previousMove = previous_ply_move(td, ply, back);
        if (previousMove == 0)
            continue;
        const int entry = td->continuation_history[1]
                                                  [get_move_piece(previousMove)]
                                                  [get_move_target(previousMove)]
                                                  [get_move_piece(move)]
                                                  [get_move_target(move)];
        score += back == 4 ? entry : entry / 2;
    }
    return score;
}

ThreatInfo compute_threats(thrawn::Position* pos, int them) {
    ThreatInfo t{0, 0, 0, 0};
    const uint64_t occupancy = pos->occupancies[both];
    const int offset = them == white ? 0 : 6;

    for (uint64_t bb = pos->piece_bitboards[P + offset]; bb; bb &= bb - 1)
        t.byPawn |= pos->pawn_attacks[them][get_lsb_index(bb)];
    for (uint64_t bb = pos->piece_bitboards[N + offset]; bb; bb &= bb - 1)
        t.byMinor |= pos->knight_attacks[get_lsb_index(bb)];
    for (uint64_t bb = pos->piece_bitboards[B + offset]; bb; bb &= bb - 1)
        t.byMinor |= get_bishop_attacks(pos, get_lsb_index(bb), occupancy);
    for (uint64_t bb = pos->piece_bitboards[R + offset]; bb; bb &= bb - 1)
        t.byRook |= get_rook_attacks(pos, get_lsb_index(bb), occupancy);

    uint64_t rest = 0;
    for (uint64_t bb = pos->piece_bitboards[Q + offset]; bb; bb &= bb - 1)
        rest |= get_queen_attacks(pos, get_lsb_index(bb), occupancy);
    for (uint64_t bb = pos->piece_bitboards[K + offset]; bb; bb &= bb - 1)
        rest |= pos->king_attacks[get_lsb_index(bb)];

    t.all = t.byPawn | t.byMinor | t.byRook | rest;
    return t;
}

void set_threats(ThreadData* td, thrawn::Position* pos) {
    td->threats[pos->ply] = compute_threats(pos, pos->colour_to_move ^ 1);
    if (SwPawnHist)
        td->pawn_index[pos->ply] = static_cast<int>(pos->structure[thrawn::StructureKeys::Pawns] & (PAWN_HISTORY_SIZE - 1));
}

// Is a piece of the side to move attacked by something cheaper?
bool threatened_by_cheaper(const ThreatInfo& t, const thrawn::Position* pos) {
    const int own = pos->colour_to_move == white ? 0 : 6;
    return (pos->piece_bitboards[Q + own] & (t.byPawn | t.byMinor | t.byRook)) ||
           (pos->piece_bitboards[R + own] & (t.byPawn | t.byMinor)) ||
           ((pos->piece_bitboards[N + own] | pos->piece_bitboards[B + own]) & t.byPawn);
}

// Is any piece of the side to move other than its king attacked at all?
bool any_threat(const ThreatInfo& t, const thrawn::Position* pos) {
    const int own = pos->colour_to_move == white ? 0 : 6;
    return t.all & pos->occupancies[pos->colour_to_move] & ~pos->piece_bitboards[K + own];
}

// Does the move take back the last move of its side?
bool undoes_last_move(ThreadData* td, int ply, int move) {
    const int last = previous_ply_move(td, ply, 2);
    return last && get_move_source(last) == get_move_target(move) && get_move_target(last) == get_move_source(move);
}

int16_t& quiet_history_entry(ThreadData* td, int side, int ply, int move) {
    const uint64_t attacked = td->threats[ply].all;
    const int from = get_move_source(move);
    const int to = get_move_target(move);
    return td->quiet_history[side][(attacked >> from) & 1][(attacked >> to) & 1][from][to];
}

int quiet_history_score(ThreadData* td, int side, int ply, int move) {
    const int fromTo = quiet_history_entry(td, side, ply, move);
    int score = fromTo * TUNE_FROM_TO / 100 + continuation_history_score(td, ply, move);
    if (SwPawnHist)
        score += td->pawn_history[td->pawn_index[ply]][get_move_piece(move)][get_move_target(move)];
    if (SwPieceTo)
        score += td->piece_to_history[get_move_piece(move)][get_move_target(move)];
    return score;
}

void update_continuation_history(ThreadData* td, int ply, int move, int bonus) {
    // The weight depends only on how far back the ply is, so a null move at one
    // ply does not change what the ply behind it receives.
    int weight = bonus;
    for (int back = 1; back <= SEARCH_CONTINUATION_HISTORY_PLIES;
         ++back, weight = weight * TUNE_CONT_DECAY / 100) {
        const int previousMove = previous_ply_move(td, ply, back);
        if (previousMove == 0) {
            continue;
        }
        update_history_entry(continuation_table(td, back, previousMove)[get_move_piece(move)]
                                                                       [get_move_target(move)],
                             weight);
    }
    for (int back = 4; back <= 6; back += 2) {
        if (!(back == 4 ? SwCont4 : SwCont6))
            continue;
        const int previousMove = previous_ply_move(td, ply, back);
        if (previousMove == 0)
            continue;
        update_history_entry(td->continuation_history[1]
                                                     [get_move_piece(previousMove)]
                                                     [get_move_target(previousMove)]
                                                     [get_move_piece(move)]
                                                     [get_move_target(move)],
                             back == 4 ? bonus / 2 : bonus * 3 / 8);
    }
}

void update_pawn_history(ThreadData* td, int ply, int move, int bonus) {
    if (SwPawnHist)
        update_history_entry(td->pawn_history[td->pawn_index[ply]][get_move_piece(move)]
                                             [get_move_target(move)],
                             bonus);
}

void update_quiet_history(ThreadData* td, int side, int ply, int move, int bonus) {
    update_history_entry(quiet_history_entry(td, side, ply, move), bonus);
    update_pawn_history(td, ply, move, bonus);
    if (SwPieceTo)
        update_history_entry(td->piece_to_history[get_move_piece(move)][get_move_target(move)], bonus);
    if (SwLowPly && ply < LOW_PLY_HISTORY_SIZE)
        update_history_entry(td->low_ply_history[ply][get_move_source(move)][get_move_target(move)],
                             bonus);
    update_continuation_history(td, ply, move,
                                bonus * TUNE_CONT_BONUS / 100);
}

// Credits or blames the quiet move that led to the node at `ply`, where `side` is to move.
void credit_previous_move(ThreadData* td, int side, int ply, int previousMove, int bonus) {
    update_history_entry(quiet_history_entry(td, side ^ 1, ply - 1, previousMove), bonus / 2);
    update_continuation_history(td, ply - 1, previousMove, bonus);
}

template <typename MoveContainer>
void penalize_quiet_history(ThreadData* td, int side, int ply,
                            const MoveContainer& moves, int depth) {
    int penalty = -history_malus(depth);
    for (int move : moves) {
        update_quiet_history(td, side, ply, move, penalty);
        if (SwMalusDecay)
            penalty = penalty * TUNE_MALUS_DECAY / 64;
    }
}

int capture_history_victim(thrawn::Position* pos, int move) {
    int victim = captured_piece(pos, move);
    if (victim == -1) {
        victim = pos->colour_to_move == white ? p : P;
    }
    return victim;
}

int capture_history_score(ThreadData* td, thrawn::Position* pos, int move) {
    if (!get_is_capture_move(move)) {
        return 0;
    }

    const int victim = capture_history_victim(pos, move);
    return td->capture_history[get_move_piece(move)]
                              [get_move_target(move)]
                              [victim];
}

void update_capture_history(ThreadData* td, thrawn::Position* pos, int move, int bonus) {
    if (!get_is_capture_move(move)) {
        return;
    }

    const int victim = capture_history_victim(pos, move);
    update_history_entry(td->capture_history[get_move_piece(move)]
                                            [get_move_target(move)]
                                            [victim],
                         bonus);
}

template <typename MoveContainer>
void penalize_capture_history(ThreadData* td, thrawn::Position* pos,
                              const MoveContainer& moves, int depth, int percent = 100) {
    const int penalty = -history_malus(depth) * TUNE_CAPTURE_MALUS / 100 * percent / 100;
    for (int move : moves) {
        if (!get_is_capture_move(move)) {
            continue;
        }

        const int victim = capture_history_victim(pos, move);
        update_history_entry(td->capture_history[get_move_piece(move)]
                                                [get_move_target(move)]
                                                [victim],
                             penalty);
    }
}

int previous_ply_move(ThreadData* td, int ply, int pliesBack) {
    const int index = ply - pliesBack;
    if (index < 0 || index > MAX_DEPTH - 1) {
        return 0;
    }
    return td->ply_moves[index];
}

bool is_counter_move(ThreadData* td, int ply, int move) {
    const int previousMove = previous_ply_move(td, ply);
    if (previousMove == 0) {
        return false;
    }
    return td->counter_moves[get_move_piece(previousMove)][get_move_target(previousMove)] == move;
}

void update_counter_move(ThreadData* td, int ply, int move) {
    const int previousMove = previous_ply_move(td, ply);
    if (previousMove == 0) {
        return;
    }
    td->counter_moves[get_move_piece(previousMove)][get_move_target(previousMove)] = move;
}

// Base reduction from the log table, then the usual node-type and history
// adjustments. History is scaled continuously rather than in fixed steps so a
// move with a strong record can buy most of its depth back.
// `extra` carries the switched adjustments, in whole plies.
int late_move_reduction(int depth, int move_number, bool is_pv_node, bool tt_pv,
                        bool is_counter, bool gives_check, bool is_capture,
                        int history, const NodeContext& context, int extra) {
    if (!is_capture)
        history += TUNE_LMR_HISTORY_OFFSET;
    if (SwLmrFrac || SwLmrMore || SwLmrExtend) {
        const int more = SwLmrMore ? 256 : 0;
        int fine = SwLmrFrac ? lmr_fine_reduction(depth, move_number) + more
                             : (lmr_fine_reduction(depth, move_number) + more) / 1024 * 1024;
        fine += 1024 * ((context.cutNode ? SEARCH_LMR_CUT_NODE_REDUCTION - (tt_pv && !SwNoCutTtPv) : 0) -
                        (is_pv_node && !SwNoLmrPv) + (!context.improving && !SwNoLmrImprove) -
                        (gives_check && !SwNoLmrCheck) - is_counter + extra);
        const int scale = is_capture ? SEARCH_LMR_CAPTURE_HISTORY_DIVISOR
                                     : SEARCH_LMR_QUIET_HISTORY_DIVISOR;
        fine -= SwLmrFrac ? std::clamp(1024 * history / scale, -1024 * SEARCH_LMR_HISTORY_CAP,
                                       1024 * SEARCH_LMR_HISTORY_CAP)
                          : 1024 * std::clamp(history / scale, -SEARCH_LMR_HISTORY_CAP,
                                              SEARCH_LMR_HISTORY_CAP);
        // A move with an outstanding record may go one ply past full depth.
        const int least = SwLmrExtend && (context.cutNode || is_pv_node) ? -1 : 0;
        return std::clamp(fine / 1024, least, std::max(0, depth - 1));
    }

    int reduction = lmr_table_reduction(depth, move_number) + extra;

    // A former PV node pays a smaller cut-node penalty: the line has been worth
    // searching before, so it should not be thrown away as cheaply.
    if (context.cutNode)
        reduction += SEARCH_LMR_CUT_NODE_REDUCTION - (tt_pv && !SwNoCutTtPv);
    if (is_pv_node && !SwNoLmrPv)
        --reduction;
    if (!context.improving && !SwNoLmrImprove)
        ++reduction;
    if (gives_check && !SwNoLmrCheck)
        --reduction;
    if (is_counter)
        --reduction;

    const int divisor = is_capture ? SEARCH_LMR_CAPTURE_HISTORY_DIVISOR
                                   : SEARCH_LMR_QUIET_HISTORY_DIVISOR;
    reduction -= std::clamp(history / divisor, -SEARCH_LMR_HISTORY_CAP,
                            SEARCH_LMR_HISTORY_CAP);

    // Floor of 0 so a well-scoring move can keep its full depth; the caller
    // skips the null-window re-search when the reduction comes back 0.
    return std::clamp(reduction, 0, std::max(0, depth - 1));
}

bool is_side_piece(int piece, int side) {
    return side == white ? piece >= P && piece <= K : piece >= p && piece <= k;
}

bool valid_promotion_piece(int side, int promoted) {
    if (!promoted) {
        return true;
    }

    if (!is_side_piece(promoted, side)) {
        return false;
    }

    const int type = promoted % 6;
    return type == KNIGHT || type == BISHOP || type == ROOK || type == QUEEN;
}

bool is_promotion_rank(int side, int source, int target) {
    return side == white ? (source >= a7 && source <= h7 && target >= a8 && target <= h8)
                         : (source >= a2 && source <= h2 && target >= a1 && target <= h1);
}

bool castle_move_is_pseudo_legal(thrawn::Position* pos, int move) {
    if (get_is_capture_move(move) || get_promoted_piece(move) ||
        get_is_double_pawn_move(move) || get_is_move_enpassant(move)) {
        return false;
    }

    const int source = get_move_source(move);
    const int target = get_move_target(move);
    const int side = pos->colour_to_move;
    const int enemy = side ^ 1;

    if (side == white && get_move_piece(move) == K && source == e1) {
        if (target == g1 && (pos->castle_rights & wks)) {
            return !get_bit(pos->occupancies[both], f1) &&
                   !get_bit(pos->occupancies[both], g1) &&
                   !is_square_under_attack(pos, e1, enemy) &&
                   !is_square_under_attack(pos, f1, enemy);
        }
        if (target == c1 && (pos->castle_rights & wqs)) {
            return !get_bit(pos->occupancies[both], b1) &&
                   !get_bit(pos->occupancies[both], c1) &&
                   !get_bit(pos->occupancies[both], d1) &&
                   !is_square_under_attack(pos, e1, enemy) &&
                   !is_square_under_attack(pos, d1, enemy);
        }
    }

    if (side == black && get_move_piece(move) == k && source == e8) {
        if (target == g8 && (pos->castle_rights & bks)) {
            return !get_bit(pos->occupancies[both], f8) &&
                   !get_bit(pos->occupancies[both], g8) &&
                   !is_square_under_attack(pos, e8, enemy) &&
                   !is_square_under_attack(pos, f8, enemy);
        }
        if (target == c8 && (pos->castle_rights & bqs)) {
            return !get_bit(pos->occupancies[both], b8) &&
                   !get_bit(pos->occupancies[both], c8) &&
                   !get_bit(pos->occupancies[both], d8) &&
                   !is_square_under_attack(pos, e8, enemy) &&
                   !is_square_under_attack(pos, d8, enemy);
        }
    }

    return false;
}

bool pawn_move_is_pseudo_legal(thrawn::Position* pos, int move) {
    const int source = get_move_source(move);
    const int target = get_move_target(move);
    const int side = pos->colour_to_move;
    const int promoted = get_promoted_piece(move);
    const bool capture = get_is_capture_move(move);
    const bool doublePush = get_is_double_pawn_move(move);
    const bool enPassant = get_is_move_enpassant(move);
    const uint64_t targetBb = square_bb(target);

    if (!valid_promotion_piece(side, promoted)) {
        return false;
    }
    if (promoted && !is_promotion_rank(side, source, target)) {
        return false;
    }
    if (!promoted && (side == white ? target >= a8 && target <= h8
                                    : target >= a1 && target <= h1)) {
        return false;
    }

    if (capture) {
        if (!(pos->pawn_attacks[side][source] & targetBb)) {
            return false;
        }
        if (doublePush) {
            return false;
        }
        if (enPassant) {
            if (target != pos->enpassant || promoted) {
                return false;
            }
            const int capturedSquare = side == white ? target + 8 : target - 8;
            const int capturedPawn = side == white ? p : P;
            return capturedSquare >= a8 && capturedSquare <= h1 &&
                   get_bit(pos->piece_bitboards[capturedPawn], capturedSquare);
        }
        return get_bit(pos->occupancies[side ^ 1], target);
    }

    if (enPassant) {
        return false;
    }

    const int singleTarget = side == white ? source - 8 : source + 8;
    if (target == singleTarget && !get_bit(pos->occupancies[both], target)) {
        return !doublePush;
    }

    const bool onStartRank = side == white ? (source >= a2 && source <= h2)
                                           : (source >= a7 && source <= h7);
    const int doubleTarget = side == white ? source - 16 : source + 16;
    if (doublePush && onStartRank && target == doubleTarget) {
        return !get_bit(pos->occupancies[both], singleTarget) &&
               !get_bit(pos->occupancies[both], target);
    }

    return false;
}

bool move_type_allows(int moveType, int move) {
    if (moveType == all_moves) {
        return true;
    }
    if (moveType == only_captures) {
        return get_is_capture_move(move) || get_promoted_piece(move);
    }
    if (moveType == only_quiets) {
        return is_quiet_move(move);
    }
    return true;
}

bool move_is_pseudo_legal(thrawn::Position* pos, int move, int moveType) {
    if (!move || !move_type_allows(moveType, move)) {
        return false;
    }

    const int source = get_move_source(move);
    const int target = get_move_target(move);
    const int piece = get_move_piece(move);
    if (source < a8 || source > h1 || target < a8 || target > h1 ||
        piece < P || piece > k) {
        return false;
    }

    const int side = pos->colour_to_move;
    if (!is_side_piece(piece, side) || !get_bit(pos->piece_bitboards[piece], source)) {
        return false;
    }

    const uint64_t targetBb = square_bb(target);
    if (pos->occupancies[side] & targetBb) {
        return false;
    }

    const bool capture = get_is_capture_move(move);
    const bool enPassant = get_is_move_enpassant(move);
    const bool castling = get_is_move_castling(move);
    if (castling) {
        return castle_move_is_pseudo_legal(pos, move);
    }

    if (get_is_double_pawn_move(move) && piece % 6 != PAWN) {
        return false;
    }
    if (enPassant && (piece % 6 != PAWN || !capture)) {
        return false;
    }
    if (get_promoted_piece(move) && piece % 6 != PAWN) {
        return false;
    }

    if (capture && !enPassant && !(pos->occupancies[side ^ 1] & targetBb)) {
        return false;
    }
    if (!capture && (pos->occupancies[side ^ 1] & targetBb)) {
        return false;
    }

    switch (piece % 6) {
        case PAWN:
            return pawn_move_is_pseudo_legal(pos, move);
        case KNIGHT:
            return !get_is_double_pawn_move(move) && !enPassant &&
                   !get_promoted_piece(move) &&
                   (pos->knight_attacks[source] & targetBb);
        case BISHOP:
            return !get_is_double_pawn_move(move) && !enPassant &&
                   !get_promoted_piece(move) &&
                   (get_bishop_attacks(pos, source, pos->occupancies[both]) & targetBb);
        case ROOK:
            return !get_is_double_pawn_move(move) && !enPassant &&
                   !get_promoted_piece(move) &&
                   (get_rook_attacks(pos, source, pos->occupancies[both]) & targetBb);
        case QUEEN:
            return !get_is_double_pawn_move(move) && !enPassant &&
                   !get_promoted_piece(move) &&
                   (get_queen_attacks(pos, source, pos->occupancies[both]) & targetBb);
        case KING:
            return !get_is_double_pawn_move(move) && !enPassant &&
                   !get_promoted_piece(move) &&
                   (pos->king_attacks[source] & targetBb);
        default:
            return false;
    }
}

// Killers and the counter move have their own picker stages ahead of the quiet
// buffer, so anything scored here is an ordinary quiet: history alone orders it,
// unclamped, or every well established quiet would tie at the clamp.
int quiet_move_score(ThreadData* td, int side, int ply, int move) {
    int score = quiet_history_score(td, side, ply, move);

    const int piece = get_move_piece(move);
    const int type = piece % 6;
    if (type == PAWN || type == KING)
        return score;

    const ThreatInfo& t = td->threats[ply];
    const uint64_t byLesser = type == QUEEN ? (t.byPawn | t.byMinor | t.byRook)
                            : type == ROOK  ? (t.byPawn | t.byMinor)
                                            : t.byPawn;
    const int value = piece_value(piece);
    const int halve = SwThreatHalf ? 1 : 0;
    if (byLesser & square_bb(get_move_target(move)))
        score -= (SEARCH_THREAT_ENTER_PENALTY * value) >> halve;
    else if (byLesser & square_bb(get_move_source(move)))
        score += (SEARCH_THREAT_ESCAPE_BONUS * value) >> halve;
    return score;
}

int tactical_move_score(thrawn::Position* pos, ThreadData* td, int move) {
    const int promotedPiece = get_promoted_piece(move);
    if (get_is_capture_move(move)) {
        const int target = capture_history_victim(pos, move);

        int score = SEARCH_TACTICAL_CAPTURE_BASE_SCORE +
                    TUNE_VICTIM * piece_value(target) / 10 -
                    piece_value(get_move_piece(move)) * TUNE_ATTACKER / (100 * SEARCH_TACTICAL_ATTACKER_DIVISOR) +
                    capture_history_score(td, pos, move) * TUNE_CAPTURE_HISTORY /
                        (100 * SEARCH_TACTICAL_CAPTURE_HISTORY_DIVISOR);
        if (promotedPiece == Q || promotedPiece == q)
            score += SEARCH_TACTICAL_QUEEN_PROMOTION_BONUS;
        else if (promotedPiece)
            score += piece_value(promotedPiece) / 2;
        return score;
    }

    if (promotedPiece == Q || promotedPiece == q)
        return SEARCH_QUEEN_PROMOTION_SCORE;
    if (promotedPiece)
        return SEARCH_QUEEN_PROMOTION_SCORE - SEARCH_TACTICAL_UNDERPROMOTION_OFFSET + piece_value(promotedPiece);

    return 0;
}

int bad_capture_score(thrawn::Position* pos, ThreadData* td, int move, int seeScore) {
    const int target = capture_history_victim(pos, move);

    return SEARCH_BAD_CAPTURE_BASE_SCORE +
           piece_value(target) / SEARCH_BAD_CAPTURE_VICTIM_DIVISOR +
           capture_history_score(td, pos, move) / SEARCH_BAD_CAPTURE_HISTORY_DIVISOR +
           std::clamp(seeScore, SEARCH_BAD_CAPTURE_SEE_FLOOR, 0);
}

bool should_classify_capture_with_see(int move) {
    const int piece = get_move_piece(move);
    return get_is_capture_move(move) && !get_promoted_piece(move) &&
           piece != K && piece != k;
}

struct PickedMove {
    int move = 0;
    int seeScore = 0;
    bool seeKnown = false;
};

// No default member initializers: this keeps ScoredMove trivially default-
// constructible so a FixedBuffer<ScoredMove, 256> can be left uninitialized on
// construction (no per-element ctor loop). Every push_back below fully
// brace-initializes all four fields, and only [0, count) is ever read.
struct ScoredMove {
    int move;
    int score;
    int seeScore;
    bool seeKnown;
    int base;
};

// What a move does to the evaluation, on the scale of quiet_signs.
int swing_odds(int swing) {
    return 26 * std::clamp(swing, -300, 300) + 97 * std::clamp(swing, -150, 50);
}

template <typename T, std::size_t Capacity>
struct FixedBuffer {
    // Backing storage is deliberately uninitialized: every access goes through
    // count (push_back / operator[] / begin()..end()), so only [0, count) is
    // touched. Value-initializing all Capacity (256) slots would memset several
    // KB per buffer on every node, and they live on the negamax hot path.
    std::array<T, Capacity> values;
    std::size_t count = 0;

    void clear() { count = 0; }
    void push_back(const T& value) {
        if (count < Capacity)
            values[count++] = value;
    }
    std::size_t size() const { return count; }
    bool empty() const { return count == 0; }
    T& operator[](std::size_t index) { return values[index]; }
    const T& operator[](std::size_t index) const { return values[index]; }
    T* begin() { return values.data(); }
    T* end() { return values.data() + count; }
    const T* begin() const { return values.data(); }
    const T* end() const { return values.data() + count; }
};

uint64_t enemy_piece_bb_after_king_move(thrawn::Position* pos, int enemy,
                                        int whitePiece, int blackPiece,
                                        uint64_t capturedTarget) {
    const int piece = enemy == white ? whitePiece : blackPiece;
    return pos->piece_bitboards[piece] & ~capturedTarget;
}

bool king_target_attacked_after_move(thrawn::Position* pos, int move) {
    const int side = pos->colour_to_move;
    const int enemy = side ^ 1;
    const int source = get_move_source(move);
    const int target = get_move_target(move);
    const uint64_t sourceBb = square_bb(source);
    const uint64_t targetBb = square_bb(target);
    const uint64_t capturedTarget =
        get_is_capture_move(move) && !get_is_move_enpassant(move) ? targetBb : 0ULL;

    uint64_t occupancy = pos->occupancies[both];
    occupancy &= ~sourceBb;
    occupancy |= targetBb;

    if (get_is_move_castling(move)) {
        if (target == g1)
            occupancy = (occupancy & ~square_bb(h1)) | square_bb(f1);
        else if (target == c1)
            occupancy = (occupancy & ~square_bb(a1)) | square_bb(d1);
        else if (target == g8)
            occupancy = (occupancy & ~square_bb(h8)) | square_bb(f8);
        else if (target == c8)
            occupancy = (occupancy & ~square_bb(a8)) | square_bb(d8);
    }

    const uint64_t enemyPawns =
        enemy_piece_bb_after_king_move(pos, enemy, P, p, capturedTarget);
    const uint64_t pawnAttackers = enemy == white
        ? pos->pawn_attacks[black][target] & enemyPawns
        : pos->pawn_attacks[white][target] & enemyPawns;
    if (pawnAttackers)
        return true;

    if (pos->knight_attacks[target] &
        enemy_piece_bb_after_king_move(pos, enemy, N, n, capturedTarget))
        return true;

    if (pos->king_attacks[target] &
        enemy_piece_bb_after_king_move(pos, enemy, K, k, capturedTarget))
        return true;

    const uint64_t enemyBishops =
        enemy_piece_bb_after_king_move(pos, enemy, B, b, capturedTarget);
    const uint64_t enemyRooks =
        enemy_piece_bb_after_king_move(pos, enemy, R, r, capturedTarget);
    const uint64_t enemyQueens =
        enemy_piece_bb_after_king_move(pos, enemy, Q, q, capturedTarget);

    if (get_bishop_attacks(pos, target, occupancy) & (enemyBishops | enemyQueens))
        return true;
    if (get_rook_attacks(pos, target, occupancy) & (enemyRooks | enemyQueens))
        return true;

    return false;
}

// Check and pin state of the side to move, built once per node from the
// current occupancy. checkMask holds the squares a non-king move must land on:
// every square when not in check, the checker and the squares between it and
// the king for a single check, none for a double check.
struct LegalityContext {
    uint64_t checkers = 0ULL;
    uint64_t pinned = 0ULL;
    uint64_t checkMask = ~0ULL;
    int kingSquare = null_sq;
};

LegalityContext make_legality_context(const thrawn::Position* pos) {
    LegalityContext context;
    const int side = pos->colour_to_move;
    const int enemy = side ^ 1;
    const uint64_t kingBb = pos->piece_bitboards[side == white ? K : k];
    if (!kingBb)
        return context;

    const int kingSquare = get_lsb_index(kingBb);
    context.kingSquare = kingSquare;

    const uint64_t occupancy = pos->occupancies[both];
    const uint64_t diagonalSliders = enemy == white
        ? (pos->piece_bitboards[B] | pos->piece_bitboards[Q])
        : (pos->piece_bitboards[b] | pos->piece_bitboards[q]);
    const uint64_t orthogonalSliders = enemy == white
        ? (pos->piece_bitboards[R] | pos->piece_bitboards[Q])
        : (pos->piece_bitboards[r] | pos->piece_bitboards[q]);

    context.checkers =
        (pos->pawn_attacks[side][kingSquare] &
         pos->piece_bitboards[enemy == white ? P : p]) |
        (pos->knight_attacks[kingSquare] &
         pos->piece_bitboards[enemy == white ? N : n]) |
        (get_bishop_attacks(pos, kingSquare, occupancy) & diagonalSliders) |
        (get_rook_attacks(pos, kingSquare, occupancy) & orthogonalSliders);

    // Seen through our own pieces, the enemy sliders aimed at the king. Each
    // one with exactly one piece between it and the king pins that piece when
    // it is ours (with none between, it is a checker).
    const uint64_t enemyPieces = pos->occupancies[enemy];
    uint64_t snipers =
        (get_bishop_attacks(pos, kingSquare, enemyPieces) & diagonalSliders) |
        (get_rook_attacks(pos, kingSquare, enemyPieces) & orthogonalSliders);
    while (snipers) {
        const int sniper = pop_lsb(snipers);
        const uint64_t blockers = pos->between_bb[kingSquare][sniper] & occupancy;
        if (blockers && !(blockers & (blockers - 1)))
            context.pinned |= blockers & pos->occupancies[side];
    }

    if (context.checkers) {
        context.checkMask = (context.checkers & (context.checkers - 1))
            ? 0ULL
            : pos->between_bb[kingSquare][get_lsb_index(context.checkers)] |
              context.checkers;
    }

    return context;
}

// Exact for every move except en passant, which can still expose the king by
// clearing two pawns off a line at once; make_move has the final say there.
bool move_passes_fast_legal_filter(thrawn::Position* pos, int move,
                                   const LegalityContext& legality) {
    const int piece = get_move_piece(move);
    if (piece % 6 == KING)
        return !king_target_attacked_after_move(pos, move);

    const int source = get_move_source(move);
    const int target = get_move_target(move);
    if (!(legality.checkMask & square_bb(target))) {
        // En passant resolves a single pawn check by removing the checker
        // from a square other than its target.
        if (!get_is_move_enpassant(move))
            return false;
        const int capturedSquare =
            pos->colour_to_move == white ? target + 8 : target - 8;
        if (legality.checkers != square_bb(capturedSquare))
            return false;
    }

    // No move along a pin line lands on the check mask (the pinned piece
    // cannot pass the king), so in check this needs no special case.
    return !(legality.pinned & square_bb(source)) ||
           (pos->line_bb[source][target] & square_bb(legality.kingSquare));
}

// Key of the position after `move`, close enough for an early TT prefetch: it
// leaves out the castling rook and rights, the en passant victim and a newly
// set en passant square, since a wrong key only wastes the hint.
uint64_t approximate_child_key(const thrawn::Position* pos, int move) {
    const int piece = get_move_piece(move);
    const int source = get_move_source(move);
    const int target = get_move_target(move);
    const int promoted = get_promoted_piece(move);
    uint64_t key = pos->zobristKey ^ pos->colour_to_move_hashkey ^
                   pos->piece_hashkey[piece][source] ^
                   pos->piece_hashkey[promoted ? promoted : piece][target];
    const int captured = pos->mailbox[target];
    if (captured >= 0)
        key ^= pos->piece_hashkey[captured][target];
    if (pos->enpassant != null_sq)
        key ^= pos->enpassant_hashkey[pos->enpassant];
    return key;
}

class MovePicker {
public:
    MovePicker(thrawn::Position* pos, ThreadData* td, int ttMove,
               bool followPv, int moveType, const LegalityContext& legality)
        : pos(pos),
          td(td),
          ttMove(ttMove),
          pvMove(followPv && !SwNoPvFollow && pos->ply < MAX_DEPTH ? td->pv_table[0][pos->ply] : 0),
          moveType(moveType),
          legality(legality),
          stage(Stage::TtMove) {}

    // Once the node has decided quiets are hopeless, skip straight past the
    // killer/counter/quiet stages instead of picking and discarding each one.
    void skip_quiets() {
        if (stage == Stage::Killer1 || stage == Stage::Killer2 ||
            stage == Stage::CounterMove || stage == Stage::GenerateQuiets ||
            stage == Stage::Quiets) {
            stage = Stage::BadTacticals;
        } else if (stage == Stage::BadQuiets) {
            stage = Stage::Done;
        }
        quietsSkipped = true;
    }

    // Called right after the table move: what to try next, before the captures.
    void try_next(int move) {
        if (!pvMove || pvMove == ttMove)
            pvMove = move;
    }

    // Order the quiets by the signs, and with `rawEval` by what they do to it.
    void use_signs(bool byEvaluation, int rawEval) {
        fitted = SwFitOrder || byEvaluation;
        evalOrder = byEvaluation;
        rawStaticEval = rawEval;
    }

    // The chance that a quiet move fails high, as log-odds in ten-thousandths:
    // a sum of what each sign was worth over a few million searched moves.
    int quiet_signs(int move, int& see) {
        const int ply = pos->ply;
        const int side = pos->colour_to_move;
        const int piece = get_move_piece(move);
        const int type = piece % 6;
        const uint64_t from = square_bb(get_move_source(move));
        const uint64_t to = square_bb(get_move_target(move));
        const ThreatInfo& t = td->threats[ply];
        see = (t.all & to) ? std::clamp(static_exchange_eval(pos, move), -900, 0) : 0;
        // The weights below were fitted with entries of up to 16384.
        const int fromTo = scaled_history(quiet_history_entry(td, side, ply, move));
        const int before = previous_ply_move(td, ply, 1);
        const int own = previous_ply_move(td, ply, 2);
        const int cont1 = scaled_history(before ? continuation_table(td, 1, before)[piece][get_move_target(move)] : 0);
        const int cont2 = scaled_history(own ? continuation_table(td, 2, own)[piece][get_move_target(move)] : 0);
        const uint64_t lesser = type == QUEEN ? (t.byPawn | t.byMinor | t.byRook)
                              : type == ROOK  ? (t.byPawn | t.byMinor)
                              : type == PAWN || type == KING ? 0ULL
                                              : t.byPawn;
        const int escape = !(lesser & to) && (lesser & from) ? piece_value(piece) : 0;
        const bool attacked = t.all & from;
        const bool check = checkSquares[type] & to;
        const bool threat = makes_threat(move);
        const bool undo = undoes_last_move(td, ply, move);
        const bool killer = move == td->killer_moves[0][ply] || move == td->killer_moves[1][ply];
        const bool counter = move == counter_move();
        if (evalOrder)
            return (15 * fromTo + 38 * cont1 + 30 * cont2) / 100 + 82 * escape / 5 + 262 * see / 5 -
                   3800 * (see < 0) + 11100 * check + 2500 * threat + 3600 * attacked - 4500 * undo +
                   2300 * killer + 1800 * counter;
        if (SwSwingTable)
            return (22 * fromTo + 53 * cont1 + 42 * cont2) / 100 +
                   8 * td->swing_history[side][get_move_source(move)][get_move_target(move)] / 5 +
                   148 * escape / 5 + 583 * see / 10 - 4200 * (see < 0) + 10300 * check + 5500 * threat +
                   5200 * attacked - 5700 * undo + 2900 * killer + 2500 * counter;
        return (44 * fromTo + 59 * cont1 + 52 * cont2) / 100 + 144 * escape / 5 + 717 * see / 10 +
               8300 * check + 5600 * threat + 5000 * attacked - 5500 * undo + 3000 * killer + 2800 * counter;
    }

    // True while handing out the history-ordered quiets.
    bool in_quiet_stage() const {
        return stage == Stage::Quiets || stage == Stage::BadQuiets;
    }

    bool next(PickedMove& picked) {
        while (stage != Stage::Done) {
            switch (stage) {
                case Stage::TtMove:
                    stage = Stage::PvMove;
                    if (try_special(ttMove, picked)) {
                        return true;
                    }
                    break;
                case Stage::PvMove:
                    stage = moveType == only_quiets ? Stage::GenerateQuiets
                                                    : Stage::GenerateTacticals;
                    if (try_special(pvMove, picked)) {
                        return true;
                    }
                    break;
                case Stage::GenerateTacticals:
                    generate_tacticals();
                    stage = Stage::GoodTacticals;
                    break;
                case Stage::GoodTacticals:
                    if (next_good_tactical(picked)) {
                        return true;
                    }
                    stage = includes_quiets() ? Stage::Killer1 : Stage::BadTacticals;
                    break;
                case Stage::Killer1:
                    stage = Stage::Killer2;
                    if (!SwNoKillers && !(fitted && SwFitKillers) && try_special_quiet(td->killer_moves[0][pos->ply], picked)) {
                        return true;
                    }
                    break;
                case Stage::Killer2:
                    stage = Stage::CounterMove;
                    if (!SwNoKillers && !SwOneKiller && !(fitted && SwFitKillers) &&
                        try_special_quiet(td->killer_moves[1][pos->ply], picked)) {
                        return true;
                    }
                    break;
                case Stage::CounterMove:
                    stage = Stage::GenerateQuiets;
                    if (!SwNoCounter && !(fitted && SwFitKillers) && try_special_quiet(counter_move(), picked)) {
                        return true;
                    }
                    break;
                case Stage::GenerateQuiets:
                    generate_quiets();
                    stage = Stage::Quiets;
                    break;
                case Stage::Quiets:
                    if (SwBadQuiets && quietIndex < quietMoves.size()) {
                        // The rest have a poor record: losing captures first.
                        const std::size_t best = select_best(quietMoves, quietIndex);
                        if (quietMoves[best].score < kBadQuietScore) {
                            stage = Stage::BadTacticals;
                            break;
                        }
                    }
                    if (next_scored(quietMoves, quietIndex, picked)) {
                        return true;
                    }
                    stage = Stage::BadTacticals;
                    break;
                case Stage::BadTacticals:
                    if (next_scored(badTacticals, badIndex, picked)) {
                        return true;
                    }
                    stage = SwBadQuiets && !quietsSkipped ? Stage::BadQuiets : Stage::Done;
                    break;
                case Stage::BadQuiets:
                    if (next_scored(quietMoves, quietIndex, picked)) {
                        return true;
                    }
                    stage = Stage::Done;
                    break;
                case Stage::Done:
                    break;
            }
        }

        return false;
    }

private:
    enum class Stage {
        TtMove,
        PvMove,
        GenerateTacticals,
        GoodTacticals,
        Killer1,
        Killer2,
        CounterMove,
        GenerateQuiets,
        Quiets,
        BadTacticals,
        BadQuiets,
        Done
    };

    static constexpr int kBadQuietScore = -7000;

    thrawn::Position* pos;
    ThreadData* td;
    int ttMove;
    int pvMove;
    int moveType;
    LegalityContext legality;
    Stage stage;
    bool quietsSkipped = false;
    bool fitted = false;
    bool evalOrder = false;
    int rawStaticEval = 0;
    FixedBuffer<ScoredMove, MAX_GENERATED_MOVES> tacticals;
    FixedBuffer<ScoredMove, MAX_GENERATED_MOVES> badTacticals;
    FixedBuffer<ScoredMove, MAX_GENERATED_MOVES> quietMoves;
    std::size_t tacticalIndex = 0;
    std::size_t badIndex = 0;
    std::size_t quietIndex = 0;
    std::array<int, 8> triedMoves;  // only [0, triedCount) is ever read
    int triedCount = 0;
    // Squares from which each piece type would give check, for quiet ordering.
    std::array<uint64_t, 6> checkSquares;
    // What each piece type would like to attack: more valuable or undefended.
    std::array<uint64_t, 6> prey;

    bool includes_quiets() const {
        return moveType == all_moves || moveType == only_quiets;
    }

    bool already_tried(int move) const {
        for (int i = 0; i < triedCount; ++i) {
            if (triedMoves[i] == move) {
                return true;
            }
        }
        return false;
    }

    void mark_tried(int move) {
        if (move && triedCount < static_cast<int>(triedMoves.size()) &&
            !already_tried(move)) {
            triedMoves[triedCount++] = move;
        }
    }

    bool try_special(int move, PickedMove& picked) {
        if (!move || already_tried(move) ||
            !move_is_pseudo_legal(pos, move, moveType) ||
            !move_passes_fast_legal_filter(pos, move, legality)) {
            return false;
        }

        mark_tried(move);
        picked = {move, 0, false};
        return true;
    }

    bool try_special_quiet(int move, PickedMove& picked) {
        if (quietsSkipped || !includes_quiets() || !is_quiet_move(move)) {
            return false;
        }
        return try_special(move, picked);
    }

    int counter_move() const {
        const int previousMove = previous_ply_move(td, pos->ply);
        if (previousMove == 0) {
            return 0;
        }
        return td->counter_moves[get_move_piece(previousMove)]
                                [get_move_target(previousMove)];
    }

    static std::size_t select_best(FixedBuffer<ScoredMove, MAX_GENERATED_MOVES>& moves,
                                   std::size_t first) {
        // Score above, position below, inverted so that the first of several
        // equals wins: the best move is a plain maximum, found without a
        // branch per move that would mispredict.
        const std::size_t size = moves.size();
        int64_t top = INT64_MIN;
        for (std::size_t i = first; i < size; ++i) {
            const int64_t key = moves[i].score * (int64_t{1} << 32) + static_cast<int64_t>(size - i);
            top = std::max(top, key);
        }
        std::swap(moves[size - static_cast<std::size_t>(top & 0xFFFFFFFF)], moves[first]);
        return first;
    }

    bool next_scored(FixedBuffer<ScoredMove, MAX_GENERATED_MOVES>& moves, std::size_t& index,
                     PickedMove& picked) {
        // No already_tried()/mark_tried() here: quietMoves and badTacticals are
        // both built after every special move (tt/pv/killers/counter) has been
        // marked tried, and add_quiet()/add_tactical()/next_good_tactical() all
        // exclude tried moves at insertion time. So nothing in these buffers is
        // ever a tried move, and no later stage reads the tried set for them.
        if (index < moves.size()) {
            const std::size_t best = select_best(moves, index);
            const ScoredMove scored = moves[best];
            ++index;
            picked = {scored.move, scored.seeScore, scored.seeKnown};
            return true;
        }
        return false;
    }

    static void score_tactical_move(int move, void* context) {
        static_cast<MovePicker*>(context)->add_tactical(move);
    }

    static void score_quiet_move(int move, void* context) {
        static_cast<MovePicker*>(context)->add_quiet(move);
    }

    void add_tactical(int move) {
        if (already_tried(move) ||
            !move_passes_fast_legal_filter(pos, move, legality)) {
            return;
        }
        int score = tactical_move_score(pos, td, move);
        if (SwRecaptureOrder && get_is_capture_move(move)) {
            const int previousMove = previous_ply_move(td, pos->ply);
            if (previousMove && get_move_target(previousMove) == get_move_target(move))
                score += 1000;
        }
        tacticals.push_back({move, score, 0, false, 0});
    }

    void add_quiet(int move) {
        if (already_tried(move) ||
            !move_passes_fast_legal_filter(pos, move, legality)) {
            return;
        }
        if (fitted && !(SwRootOrder && pos->ply == 0)) {
            int see = 0;
            const int signs = quiet_signs(move, see);
            quietMoves.push_back({move, signs, see, true, signs});
            return;
        }
        int score = quiet_move_score(td, pos->colour_to_move, pos->ply, move);
        // At the root, what earlier iterations spent on a move says best how
        // hard it is to refute.
        if (SwRootOrder && pos->ply == 0 && td->root_depth > 2)
            score = static_cast<int>(std::min<long long>(td->rootNodes(move), 1LL << 30));
        if (SwLowPly && pos->ply < LOW_PLY_HISTORY_SIZE)
            score += 4 * td->low_ply_history[pos->ply][get_move_source(move)][get_move_target(move)] /
                     (1 + pos->ply);
        if (SwCheckBonus &&
            (checkSquares[get_move_piece(move) % 6] & square_bb(get_move_target(move))) &&
            static_exchange_eval(pos, move) >= TUNE_CHECK_SAFE)
            score += TUNE_CHECK_BONUS;
        if (SwThreatMake && makes_threat(move))
            score += TUNE_THREAT_BONUS;
        if (SwOldKiller && pos->ply >= 2 && move == td->killer_moves[0][pos->ply - 2])
            score += TUNE_OLD_KILLER;
        if (SwOrderUndo && undoes_last_move(td, pos->ply, move))
            score -= 6000;
        if (SwOrderPassed && is_passed_push(pos, move))
            score += 5000;
        if (SwNullThreat && get_move_source(move) == td->null_threat[pos->ply])
            score += 7000;
        quietMoves.push_back({move, score, 0, false, 0});
    }

    // Does the move safely attack something worth taking that it did not attack before?
    bool makes_threat(int move) const {
        const int type = get_move_piece(move) % 6;
        const int from = get_move_source(move);
        const int to = get_move_target(move);
        if (!prey[type] || (td->threats[pos->ply].all & square_bb(to)))
            return false;
        const uint64_t occupancy = pos->occupancies[both];
        const auto reach = [&](int square, uint64_t occ) {
            switch (type) {
                case PAWN:   return pos->pawn_attacks[pos->colour_to_move][square];
                case KNIGHT: return pos->knight_attacks[square];
                case BISHOP: return get_bishop_attacks(pos, square, occ);
                case ROOK:   return get_rook_attacks(pos, square, occ);
                case QUEEN:  return get_queen_attacks(pos, square, occ);
                default:     return uint64_t{0};
            }
        };
        const uint64_t hit = reach(to, occupancy & ~square_bb(from)) & prey[type];
        return hit && (hit & ~reach(from, occupancy));
    }

    void generate_tacticals() {
        MoveList moves(score_tactical_move, this);
        generate_moves(pos, only_captures, moves);
    }

    void generate_quiets() {
        if (quietsSkipped || !includes_quiets()) {
            return;
        }

        if (SwCheckBonus || fitted) {
            const int enemy = pos->colour_to_move ^ 1;
            const uint64_t king = pos->piece_bitboards[enemy == white ? K : k];
            checkSquares.fill(0ULL);
            if (king) {
                const int square = get_lsb_index(king);
                checkSquares[PAWN] = pos->pawn_attacks[enemy][square];
                checkSquares[KNIGHT] = pos->knight_attacks[square];
                checkSquares[BISHOP] = get_bishop_attacks(pos, square, pos->occupancies[both]);
                checkSquares[ROOK] = get_rook_attacks(pos, square, pos->occupancies[both]);
                checkSquares[QUEEN] = checkSquares[BISHOP] | checkSquares[ROOK];
            }
        }

        if (SwThreatMake || fitted) {
            const int enemy = pos->colour_to_move ^ 1;
            const int offset = enemy == white ? 0 : 6;
            const uint64_t queens = pos->piece_bitboards[Q + offset];
            const uint64_t rooks = pos->piece_bitboards[R + offset];
            const uint64_t pieces = queens | rooks | pos->piece_bitboards[B + offset] | pos->piece_bitboards[N + offset];
            const uint64_t loose = pieces & ~td->threats[pos->ply].all;
            prey = {pieces, loose | rooks | queens, loose | rooks | queens, loose | queens, loose, 0ULL};
        }

        MoveList moves(score_quiet_move, this);
        generate_moves(pos, only_quiets, moves);

        // Deep enough that looking at every move is cheap next to searching one.
        if (evalOrder && !(SwRootOrder && pos->ply == 0)) {
            nnue_prepare_children(pos);
            for (ScoredMove& m : quietMoves) {
                pos->ply++;
                if (make_move_known_legal(pos, m.move, all_moves, pos->ply)) {
                    m.score = m.base + swing_odds(-evaluate(pos) - rawStaticEval);
                    unmake_move(pos, pos->ply);
                }
                pos->ply--;
            }
        }
    }

    bool next_good_tactical(PickedMove& picked) {
        while (tacticalIndex < tacticals.size()) {
            const std::size_t best = select_best(tacticals, tacticalIndex);
            ScoredMove scored = tacticals[best];
            ++tacticalIndex;

            if (already_tried(scored.move)) {
                continue;
            }

            if (should_classify_capture_with_see(scored.move)) {
                scored.seeScore = static_exchange_eval(pos, scored.move);
                scored.seeKnown = true;
                const int least = SwGoodCapHist
                    ? -(piece_value(capture_history_victim(pos, scored.move)) * 7 / 18 +
                        capture_history_score(td, pos, scored.move) / 57)
                    : SwGoodCapEqual ? -30 : 0;
                if (scored.seeScore < least) {
                    scored.score = bad_capture_score(pos, td, scored.move, scored.seeScore);
                    badTacticals.push_back(scored);
                    continue;
                }
            }

            mark_tried(scored.move);
            picked = {scored.move, scored.seeScore, scored.seeKnown};
            return true;
        }
        return false;
    }
};

int negamax_impl(thrawn::Position* pos, ThreadData* td, int depth, int alpha,
                 int beta, bool cutNode, int excludedMove);

// Legal moves collected by the generator as it goes.
struct LegalCollector {
    thrawn::Position* pos;
    const LegalityContext& legality;
    FixedBuffer<int, MAX_GENERATED_MOVES> moves;

    static void collect(int move, void* context) {
        auto* self = static_cast<LegalCollector*>(context);
        if (move_passes_fast_legal_filter(self->pos, move, self->legality))
            self->moves.push_back(move);
    }
};

bool has_single_reply(thrawn::Position* pos, const LegalityContext& legality) {
    LegalCollector collector{pos, legality, {}};
    MoveList list(LegalCollector::collect, &collector);
    generate_moves(pos, all_moves, list);
    return collector.moves.size() == 1;
}

// A pawn push to the sixth rank or beyond that no enemy pawn can stop.
bool is_passed_push(const thrawn::Position* pos, int move) {
    if (get_move_piece(move) % 6 != PAWN)
        return false;
    const bool whiteMoves = pos->colour_to_move == white;
    const int target = get_move_target(move);
    const int row = target >> 3;  // 0 is the eighth rank
    if (whiteMoves ? row > 2 : row < 5)
        return false;
    if (row == 0 || row == 7)
        return true;
    const uint64_t file = 0x0101010101010101ULL << (target & 7);
    const uint64_t files = file | ((file & ~0x0101010101010101ULL) >> 1) | ((file & ~0x8080808080808080ULL) << 1);
    const uint64_t ahead = whiteMoves ? (1ULL << (8 * row)) - 1 : ~0ULL << (8 * (row + 1));
    return (files & ahead & pos->piece_bitboards[whiteMoves ? p : P]) == 0;
}

// Does the move take a piece out of an attack by a cheaper one?
bool escapes_threat(const ThreadData* td, int ply, int move) {
    const int type = get_move_piece(move) % 6;
    if (type == PAWN || type == KING)
        return false;
    const ThreatInfo& t = td->threats[ply];
    const uint64_t byLesser = type == QUEEN ? (t.byPawn | t.byMinor | t.byRook)
                            : type == ROOK  ? (t.byPawn | t.byMinor)
                                            : t.byPawn;
    return (byLesser & square_bb(get_move_source(move))) && !(byLesser & square_bb(get_move_target(move)));
}

// Moves between two positions of the game, found by the difference of their
// keys: every reversible move of every piece, in a cuckoo hash table.
struct CuckooTable {
    std::array<uint64_t, 8192> keys{};
    std::array<uint16_t, 8192> squares{};

    static int first(uint64_t key) { return static_cast<int>(key & 0x1fff); }
    static int second(uint64_t key) { return static_cast<int>((key >> 16) & 0x1fff); }

    explicit CuckooTable(const thrawn::Position* pos) {
        for (int piece = P; piece <= k; ++piece) {
            const int type = piece % 6;
            if (type == PAWN)
                continue;
            for (int a = 0; a < 64; ++a) {
                const uint64_t reach = type == KNIGHT ? pos->knight_attacks[a]
                                     : type == BISHOP ? get_bishop_attacks(pos, a, 0ULL)
                                     : type == ROOK   ? get_rook_attacks(pos, a, 0ULL)
                                     : type == QUEEN  ? get_queen_attacks(pos, a, 0ULL)
                                                      : pos->king_attacks[a];
                for (int b = a + 1; b < 64; ++b) {
                    if (!(reach & square_bb(b)))
                        continue;
                    uint64_t key = pos->piece_hashkey[piece][a] ^ pos->piece_hashkey[piece][b] ^
                                   pos->colour_to_move_hashkey;
                    uint16_t move = static_cast<uint16_t>(a | (b << 6));
                    int slot = first(key);
                    while (true) {
                        std::swap(keys[slot], key);
                        std::swap(squares[slot], move);
                        if (move == 0)
                            break;
                        slot = slot == first(key) ? second(key) : first(key);
                    }
                }
            }
        }
    }
};

// Can the side to move repeat an earlier position with its next move?
bool upcoming_repetition(const thrawn::Position* pos) {
    if (pos->fifty_move < 3)
        return false;

    static const CuckooTable cuckoo(pos);
    // repetition_table[repetition_index - k] is the position k + 1 plies back.
    const int oldest = std::max(0, pos->repetition_index - pos->fifty_move + 1);
    for (int back = 3; pos->repetition_index - back + 1 >= oldest; back += 2) {
        // Nothing before a null move is reachable by moving back.
        if ((back <= pos->ply && (pos->undo_stack[pos->ply - back + 1].move == 0 ||
                                  pos->undo_stack[pos->ply - back + 2].move == 0)) ||
            (back == 3 && pos->ply >= 1 && pos->undo_stack[pos->ply].move == 0))
            return false;
        const uint64_t difference =
            pos->zobristKey ^ pos->repetition_table[pos->repetition_index - back + 1];
        int slot = CuckooTable::first(difference);
        if (cuckoo.keys[slot] != difference) {
            slot = CuckooTable::second(difference);
            if (cuckoo.keys[slot] != difference)
                continue;
        }
        const int a = cuckoo.squares[slot] & 63;
        const int b = cuckoo.squares[slot] >> 6;
        if (pos->between_bb[a][b] & pos->occupancies[both])
            continue;
        const int piece = pos->mailbox[a] >= 0 ? pos->mailbox[a] : pos->mailbox[b];
        if (piece < 0 || (piece < p) != (pos->colour_to_move == white))
            continue;
        if (SwRepStrict && back >= pos->ply)
            continue;
        return true;
    }
    return false;
}

} // namespace

int negamax(thrawn::Position* pos, ThreadData* td, int depth, int alpha, int beta)
{
    return negamax_impl(pos, td, depth, alpha, beta, false, 0);
}

namespace {

// Asks the table about the position after the table move: does it agree on which
// side of beta this node lies?
bool table_agrees(thrawn::Position* pos, int ttMove, int ttScore, int beta, const LegalityContext& legality) {
    if (!ttMove || is_mate_score(ttScore) || !move_is_pseudo_legal(pos, ttMove, all_moves) ||
        !move_passes_fast_legal_filter(pos, ttMove, legality))
        return true;
    pos->ply++;
    pos->repetition_index++;
    pos->repetition_table[pos->repetition_index] = pos->zobristKey;
    if (!make_move_known_legal(pos, ttMove, all_moves, pos->ply)) {
        pos->ply--;
        pos->repetition_index--;
        return true;
    }
    int depth = 0, move = 0, score = 0, flag = BOUND_NONE, staticEval = no_hashmap_entry;
    bool wasPv = false;
    const bool hit = tt->probe(pos, depth, move, score, flag, staticEval, wasPv);
    unmake_move(pos, pos->ply);
    pos->ply--;
    pos->repetition_index--;
    return !hit || flag == BOUND_NONE || (ttScore >= beta) == (-score >= beta);
}

int negamax_impl(thrawn::Position* pos, ThreadData* td, int depth, int alpha,
                 int beta, bool cutNode, int excludedMove)
{
    int score = 0;
    int bestScore = -SEARCH_INFINITY;
    int bestMove = 0;
    int hashFlag = BOUND_UPPER;
    // raw: what goes in the TT. static_eval: correction-adjusted, what trains
    // correction history. eval: static_eval refined by the TT bound, what the
    // pruning decisions read.
    int raw_static_eval = no_hashmap_entry;
    int static_eval = 0;
    int eval = 0;
    NodeContext nodeContext;
    const bool excludedNode = excludedMove != 0;

    if (stopped.load(std::memory_order_relaxed) == 1)
        return alpha;

    // Only the main worker consumes stdin; helpers just observe the shared stop flag.
    // Counted off a dedicated tick rather than td->nodes: TT cutoffs return
    // before count_node(), which would otherwise pin nodes on a multiple of the
    // batch and fire an ioctl at every node in a cutoff-heavy region.
    if (td->thread_id == 0 && --td->check_counter <= 0)
    {
        td->check_counter = NODE_COUNTER_BATCH;
        communicate();
        if (stopped.load(std::memory_order_relaxed) == 1)
            return alpha;
    }

    // Reset before any early return. A parent copies this node's PV row using
    // pv_length[ply], so a node that returns without searching has to leave an
    // empty row behind rather than whatever an unrelated line left there.
    td->pv_length[pos->ply] = pos->ply;

    // Keep PV and move-ordering arrays inside their fixed search horizon.
    if (pos->ply >= MAX_DEPTH - 1)
        return evaluate(pos);

    // Killers are indexed by ply, so without this a subtree inherits whatever
    // an unrelated sibling line left at ply+2 and orders on a refutation that
    // has nothing to do with the current position.
    if (!SwNoKillerReset && pos->ply + 2 < MAX_DEPTH)
    {
        td->killer_moves[0][pos->ply + 2] = 0;
        td->killer_moves[1][pos->ply + 2] = 0;
    }
    td->cutoff_count[pos->ply + 2] = 0;

    // How far the parent reduced this node; read once, so that nothing else
    // searched from the same parent sees it.
    int priorReduction = 0;
    if (pos->ply)
    {
        priorReduction = td->reduction_stack[pos->ply - 1];
        td->reduction_stack[pos->ply - 1] = 0;
    }

    if (SwCuckoo && pos->ply && alpha < 0 && upcoming_repetition(pos))
    {
        alpha = draw_score(td);
        if (alpha >= beta)
            return alpha;
    }

    if (pos->ply && isRepetition(pos))
        return draw_score(td);
    if (pos->fifty_move >= 100)
        return fifty_move_score(pos);

    // Mate distance pruning
    if (pos->ply)
    {
        alpha = std::max(alpha, -mateVal + pos->ply);
        beta = std::min(beta, mateVal - pos->ply - 1);
        if (alpha >= beta)
            return alpha;
    }

    const bool isPvNode = (beta - alpha) > 1;
    if (pos->ply == 0)
        td->root_delta = beta - alpha;

    const LegalityContext legality = make_legality_context(pos);
    const bool inCheck = legality.checkers != 0ULL;

    // Check extension, applied before the TT probe so the stored entry matches
    // the depth actually searched.
    if (inCheck && !SwNoCheckExt)
        depth += SEARCH_CHECK_EXTENSION;

    if (depth <= 0)
    {
        td->quiescence_entry = SwQsChecks;
        return quiescence(pos, td, alpha, beta);
    }

    // Transposition Table lookup
    int ttDepth = 0;
    int ttMove = 0;
    int ttFlag = BOUND_NONE;
    int ttScore = 0;
    int ttStaticEval = no_hashmap_entry;
    bool ttWasPv = false;
    const bool ttHit = tt->probe(pos, ttDepth, ttMove, ttScore, ttFlag, ttStaticEval, ttWasPv);
    // Sticky PV marking: a node that has ever been on a PV keeps a wider
    // margin and a smaller reduction for the rest of the search.
    const bool ttPv = isPvNode || (ttHit && ttWasPv && !SwNoTtPv);
    // Close to the 50-move horizon a stored score may belong to a line that is
    // now a draw, so do not trust it for a cutoff.
    td->tt_pv_stack[pos->ply] = ttPv;
    const int previousMove = previous_ply_move(td, pos->ply);
    const bool previousQuiet = previousMove != 0 && is_quiet_move(previousMove);
    if (ttHit && !excludedNode &&
        ttDepth >= depth + (SwTtHighDepth && ttScore >= beta) && !isPvNode &&
        (!SwTtCutNode || depth > 5 || cutNode == (ttScore >= beta)) &&
        pos->fifty_move < 90)
    {
        if ((ttFlag == BOUND_EXACT
             || (ttFlag == BOUND_LOWER && ttScore >= beta)
             || (ttFlag == BOUND_UPPER && ttScore <= alpha)) &&
            (!SwTtVerify || depth < 8 || table_agrees(pos, ttMove, ttScore, beta, legality)))
        {
            // Nothing here answers the opponent's quiet move, the table says.
            if (SwTtLowBonus && ttScore <= alpha && previousQuiet)
            {
                const int bonus = history_bonus(depth) / 2;
                update_history_entry(quiet_history_entry(td, pos->colour_to_move ^ 1, pos->ply - 1, previousMove),
                                     bonus / 2);
                update_continuation_history(td, pos->ply - 1, previousMove, bonus);
            }
            if (ttScore >= beta)
            {
                if (SwTtCutCapHist && ttMove && get_is_capture_move(ttMove))
                    update_capture_history(td, pos, ttMove, std::min(history_bonus(depth), 1100) / 2);
                if (SwTtCutHist && ttMove && is_quiet_move(ttMove))
                {
                    set_threats(td, pos);
                    update_quiet_history(td, pos->colour_to_move, pos->ply, ttMove,
                                         std::min(history_bonus(depth), 1100) * TUNE_TT_CUT_BONUS / 100);
                }
                if (SwPrevMalus && previousQuiet && td->move_count_stack[pos->ply - 1] <= 3)
                    update_continuation_history(td, pos->ply - 1, previousMove, -1200);
                if (SwTtCutBlend && !is_mate_score(ttScore) && !is_mate_score(beta))
                    return (3 * ttScore + beta) / 4;
            }
            return ttScore;
        }
    }
    if (SwPvTtCut && isPvNode && pos->ply && ttHit && !excludedNode && ttFlag == BOUND_EXACT &&
        ttDepth > depth && pos->fifty_move < 90)
        return ttScore;
    // An upper bound far below alpha, from a search almost as deep.
    if (SwTtShallowLow && ttHit && !excludedNode && !isPvNode && ttFlag == BOUND_UPPER && ttDepth > 0 &&
        ttDepth < depth && ttDepth >= depth - 3 && !is_mate_score(ttScore) && !is_mate_score(alpha) &&
        ttScore <= alpha - 60 - 80 * (depth - ttDepth) && pos->fifty_move < 90)
        return ttScore;

    count_node(td);

    // How far the tables had to correct the network here: a measure of how
    // little its verdict can be trusted.
    int correctionSize = 0;
    if (!inCheck)
    {
        raw_static_eval = evaluate_static(pos, ttStaticEval, ttHit);
        if (SwEvalTt && !ttHit && !excludedNode)
            tt->store(pos, 0, 0, BOUND_NONE, 0, raw_static_eval, ttPv);
        if (SwCorrThreat)
            set_threats(td, pos);
        const int correction = correction_value(td, pos);
        correctionSize = std::abs(correction);
        static_eval = corrected_static_eval(pos, raw_static_eval,
                                            correction + td->optimism[pos->colour_to_move]);
    }
    else
    {
        // Carry the eval from two plies back through checks so the improving
        // trend stays defined instead of resetting at every check in the line.
        static_eval = pos->ply >= 2 ? td->static_eval_stack[pos->ply - 2]
                                    : no_hashmap_entry;
    }
    eval = static_eval;
    td->static_eval_stack[pos->ply] = static_eval;
    td->in_check_stack[pos->ply] = inCheck;

    nodeContext = make_node_context(td, pos->ply, static_eval, cutNode);

    if (pos->ply && !inCheck && !excludedNode &&
        td->static_eval_stack[pos->ply - 1] != no_hashmap_entry)
    {
        // What the previous move did to the evaluation, from this side's view:
        // negative when it gained for the side that played it.
        const int swing = static_eval + td->static_eval_stack[pos->ply - 1];
        if (SwEvalHist && previousQuiet && !td->in_check_stack[pos->ply - 1])
        {
            const int bonus = std::clamp(-20 * swing, -2000, 2000) + 600;
            update_history_entry(quiet_history_entry(td, pos->colour_to_move ^ 1, pos->ply - 1,
                                                     previousMove),
                                 bonus);
            update_pawn_history(td, pos->ply - 1, previousMove, bonus);
        }
        if (SwEvalHistLite && previousQuiet && !td->in_check_stack[pos->ply - 1])
            update_history_entry(quiet_history_entry(td, pos->colour_to_move ^ 1, pos->ply - 1,
                                                     previousMove),
                                 (std::clamp(-TUNE_EVAL_HIST_SLOPE * swing / 100, -400, 400) + TUNE_EVAL_HIST_OFFSET) * TUNE_EVAL_HIST / 100);
        if (SwSwingTable && previousQuiet && !td->in_check_stack[pos->ply - 1])
        {
            int16_t& average = td->swing_history[pos->colour_to_move ^ 1][get_move_source(previousMove)]
                                                [get_move_target(previousMove)];
            average = static_cast<int16_t>(average + (std::clamp(-swing, -300, 300) * 32 - average) / 16);
        }
        if (SwEvalHistCont && previousQuiet && !td->in_check_stack[pos->ply - 1])
            update_continuation_history(td, pos->ply - 1, previousMove, std::clamp(-2 * swing, -200, 200));
        if ((SwHindsight || SwHindsightUp) && priorReduction >= 3 && !nodeContext.opponentWorsening)
            ++depth;
        else if ((SwHindsight || SwHindsightDown) && priorReduction >= 1 && depth >= 2 && swing > 95)
            --depth;
    }

    // A TT score whose bound points the same way is a better estimate of this
    // node than the static eval, so pruning uses it. static_eval keeps the
    // unrefined value: it is the correction-history training target, and
    // feeding a search result back in would train the table on its own output.
    if (!SwNoTtEval && !inCheck && ttHit && ttFlag != BOUND_NONE && !is_mate_score(ttScore) &&
        (ttFlag == BOUND_EXACT ||
         (ttFlag == BOUND_LOWER && ttScore > eval) ||
         (ttFlag == BOUND_UPPER && ttScore < eval)))
    {
        eval = ttScore;
        if (SwTrendTt)
            td->static_eval_stack[pos->ply] = eval;
    }

    const bool ourNonPawnMaterial = hasNonPawnMaterial(pos, pos->colour_to_move);
    bool threatsKnown = SwCorrThreat && !inCheck;
    auto node_threats = [&]() -> const ThreatInfo& {
        if (!threatsKnown) {
            set_threats(td, pos);
            threatsKnown = true;
        }
        return td->threats[pos->ply];
    };
    td->null_threat[pos->ply] = null_sq;

    int staticOdds = 0;
    const bool useStaticOdds = (SwOddsRfp || SwOddsRazor) && !excludedNode && !inCheck && !ttPv && pos->ply > 0 &&
                               depth <= 11 && !is_mate_score(beta) && !is_mate_score(eval);
    if (useStaticOdds)
    {
        const int before = td->static_eval_stack[pos->ply - 1];
        const int own = pos->ply >= 2 ? td->static_eval_stack[pos->ply - 2] : no_hashmap_entry;
        staticOdds = static_odds(eval - beta,
            {depth, nodeContext.improving, nodeContext.opponentWorsening, cutNode, previousQuiet, ttMove != 0,
             ttMove && get_is_capture_move(ttMove), ttFlag == BOUND_UPPER, ttFlag == BOUND_LOWER, correctionSize,
             priorReduction, previousMove ? td->move_count_stack[pos->ply - 1] : 1,
             own != no_hashmap_entry ? static_eval - own : 0, before != no_hashmap_entry ? static_eval + before : 0,
             static_eval - eval});
    }

    // Razoring
    if (!SwNoRazor && !excludedNode && !inCheck && !isPvNode && !(SwRazorNoTtPv && ttPv) && pos->ply > 0 && !is_mate_score(alpha) &&
        (SwOddsRazor && useStaticOdds
             ? depth <= 8 && eval < alpha && staticOdds < -TUNE_ODDS_RAZOR - 350 * depth
             : eval < alpha - razor_margin(depth)))
    {
        const int value = quiescence(pos, td, alpha, beta);
        if (!SwRazorVerify || value <= alpha || stopped.load(std::memory_order_relaxed) == 1)
        {
            if (SwRazorBonus && value <= alpha && previousQuiet)
                credit_previous_move(td, pos->colour_to_move, pos->ply, previousMove, history_bonus(depth) / 3);
            return value;
        }
    }

    if (SwOddsRfp && useStaticOdds && eval >= beta &&
        staticOdds >= TUNE_ODDS_RFP + kOddsByDepth[depth] * TUNE_ODDS_RFP_STRETCH / 100)
    {
        if (SwRfpMalus && previousQuiet)
            credit_previous_move(td, pos->colour_to_move, pos->ply, previousMove, -30 * std::min(depth, 8));
        return (eval * TUNE_RFP_BLEND + beta * (100 - TUNE_RFP_BLEND)) / 100;
    }

    // Reverse futility pruning
    if (!(SwOddsRfp && !ttPv) && !excludedNode && !inCheck && (SwRfpTtPv ? !isPvNode : !ttPv) &&
        depth <= SEARCH_REVERSE_FUTILITY_MAX_DEPTH && eval >= beta &&
        !is_mate_score(beta) && !is_mate_score(eval) &&
        (!SwRfpTtMove || !ttMove || !is_quiet_move(ttMove)))
    {
        const int spare = eval - reverse_futility_margin(depth, nodeContext) * (ttPv ? 3 : 2) / 2 *
                                     (SwRfpNoHit && cutNode && !ttHit ? 4 : 5) / 5 *
                                     (SwRfpQuad ? 10 + depth : 14) / 14 -
                          (SwRfpCorr ? correctionSize * TUNE_RFP_CORR / 100 : 0) -
                          (SwRfpParentHist && previousQuiet
                               ? std::clamp(td->history_stack[pos->ply - 1] / 300, -50, 50) : 0) -
                          TUNE_RFP_BASE - beta;
        bool prune = spare >= 0;
        // The margin is wider where the opponent already threatens something,
        // and narrower where nothing is attacked at all.
        if (SwRfpThreat && prune && spare < TUNE_RFP_THREAT && threatened_by_cheaper(node_threats(), pos))
            prune = false;
        else if (SwRfpCalm && !prune && spare >= -45 && !any_threat(node_threats(), pos))
            prune = true;
        if (prune)
        {
            if (SwRfpMalus && previousQuiet)
                credit_previous_move(td, pos->colour_to_move, pos->ply, previousMove, -30 * std::min(depth, 8));
            return (eval * TUNE_RFP_BLEND + beta * (100 - TUNE_RFP_BLEND)) / 100;
        }
    }

    bool nullFailed = false;
    // Null-move pruning.
    // The only structural restriction is "no two null moves in a row": a pass
    // answered by a pass is the same position two tempi later. ply_moves[ply-1]
    // is the move that reached this node and is 0 for a null move, so the
    // previous-move test states that rule directly.
    if (!SwNoNmp && !excludedNode && !inCheck && (cutNode || (SwNmpAll && !isPvNode)) && !(SwNmpNoTtPv && ttPv) &&
        depth >= SEARCH_NULL_MOVE_MIN_DEPTH &&
        eval >= beta + TUNE_NMP_EVAL && ourNonPawnMaterial && previous_ply_move(td, pos->ply) != 0 &&
        pos->ply >= td->nmpMinPly &&
        (!SwNmpMargin || static_eval >= beta + TUNE_NMP_MARGIN - 10 * depth) &&
        (!SwNmpNoTtCap || !ttMove || !get_is_capture_move(ttMove) || ttFlag == BOUND_UPPER) &&
        !is_mate_score(beta) && !is_mate_score(eval) &&
        (!SwNmpThreat || eval >= beta + 200 || !threatened_by_cheaper(node_threats(), pos)))
    {
        td->cutoff_move[pos->ply + 1] = 0;
        td->history_stack[pos->ply] = 0;
        nnue_prepare_children(pos);
        pos->ply++;
        td->ply_moves[pos->ply - 1] = 0;
        pos->repetition_index++;
        pos->repetition_table[pos->repetition_index] = pos->zobristKey;
        make_null_move(pos, pos->ply);
        tt->prefetch(pos->zobristKey);

        const int reduction = null_move_reduction(depth, eval, beta, nodeContext);
        score = -negamax_impl(pos, td, depth - 1 - reduction, -beta, -beta + 1, false, 0);

        unmake_null_move(pos, pos->ply);
        pos->ply--;
        pos->repetition_index--;

        if (stopped.load(std::memory_order_relaxed) == 1)
            return alpha;

        if (score >= beta && !is_mate_score(score))
        {
            // Verification is what catches zugzwang, so it must not be able to
            // reproduce the fail-high with the trick it is checking. A non-zero
            // nmpMinPly means this node already sits inside a verification
            // search, where recursing again costs an exponential number of
            // re-searches for nothing.
            if (SwNmpBlend)
                score = (score + beta) / 2;
            if (SwNmpMalus && previousQuiet)
                credit_previous_move(td, pos->colour_to_move, pos->ply, previousMove, -history_malus(depth) / 4);
            if (SwNoNmpVerify || depth < SEARCH_NULL_MOVE_VERIFICATION_DEPTH || td->nmpMinPly != 0)
                return score;

            const int verificationDepth = std::max(1, depth - reduction);
            // Suppress null moves over the shallow part of the verification
            // subtree only; deeper down the position has changed enough that a
            // pass is informative again.
            td->nmpMinPly = pos->ply + 3 * verificationDepth / 4;
            const int verification =
                negamax_impl(pos, td, verificationDepth, beta - 1, beta, false, 0);
            td->nmpMinPly = 0;

            if (stopped.load(std::memory_order_relaxed) == 1)
                return alpha;

            if (verification >= beta)
                return score;
        }
        nullFailed = score < beta;
        // The capture that answered the pass is what the opponent threatens.
        if (nullFailed && SwNullThreat && td->cutoff_move[pos->ply + 1] &&
                 get_is_capture_move(td->cutoff_move[pos->ply + 1]))
            td->null_threat[pos->ply] = get_move_target(td->cutoff_move[pos->ply + 1]);
    }

    if (SwImprovingBeta && !inCheck && static_eval >= beta + TUNE_IMPROVING_BETA)
        nodeContext.improving = true;

    // ProbCut
    const int probCutDepth = SwProbcutShallow ? std::max(0, depth - 5)
                                              : depth - 1 - SEARCH_PROBCUT_REDUCTION -
                                                    (SwProbcutEval && depth - 1 > SEARCH_PROBCUT_REDUCTION
                                                         ? std::clamp((static_eval - beta) / 300, 0,
                                                                      depth - 2 - SEARCH_PROBCUT_REDUCTION)
                                                         : 0);
    const int probCutMargin = probcut_margin(nodeContext);
    if (!SwNoProbcut && (!SwProbcutCut || cutNode) && !excludedNode && !inCheck && !isPvNode && ourNonPawnMaterial &&
        (SwProbcutShallow ? depth >= 3 : depth >= SEARCH_PROBCUT_MIN_DEPTH && probCutDepth > 0) &&
        !is_mate_score(beta) && beta < mateScore - probCutMargin)
    {
        const int probCutBeta = beta + probCutMargin;
        const bool ttRefutesProbCut =
            ttHit && ttDepth >= depth - SEARCH_PROBCUT_REDUCTION &&
            (ttFlag == BOUND_EXACT || ttFlag == BOUND_UPPER) &&
            ttScore < probCutBeta;

        if (!ttRefutesProbCut)
        {
            MovePicker probCutPicker(pos, td, ttMove, false, only_captures, legality);
            PickedMove probCutPicked;
            int probCutTried = 0;
            while (!(SwProbcutFew && probCutTried >= 3) && probCutPicker.next(probCutPicked))
            {
                const int move = probCutPicked.move;
                if (!get_promoted_piece(move))
                {
                    const int seeScore = probCutPicked.seeKnown
                        ? probCutPicked.seeScore
                        : static_exchange_eval(pos, move);
                    // Only a capture that wins enough material to lift the static
                    // eval over probCutBeta on its own is worth the search.
                    if (seeScore < std::max(SEARCH_PROBCUT_SEE_MARGIN,
                                            (probCutBeta - static_eval) * TUNE_PROBCUT_SEE / 100))
                        continue;
                }

                const int parentPly = pos->ply;
                pos->ply++;
                pos->repetition_index++;
                pos->repetition_table[pos->repetition_index] = pos->zobristKey;

                if (!make_move_known_legal(pos, move, all_moves, pos->ply))
                {
                    pos->ply--;
                    pos->repetition_index--;
                    continue;
                }
                tt->prefetch(pos->zobristKey);
                td->ply_moves[parentPly] = move;
                td->history_stack[parentPly] = 0;
                prefetch_corrections(td, pos);
                ++probCutTried;

                const bool savedFollowPv = td->follow_pv_flag;
                td->follow_pv_flag = false;

                score = -quiescence(pos, td, -probCutBeta, -probCutBeta + 1);
                if (score >= probCutBeta && probCutDepth > 0)
                {
                    score = -negamax_impl(pos, td, probCutDepth, -probCutBeta,
                                          -probCutBeta + 1, !cutNode, 0);
                }

                td->follow_pv_flag = savedFollowPv;

                unmake_move(pos, pos->ply);
                pos->ply--;
                pos->repetition_index--;

                if (stopped.load(std::memory_order_relaxed) == 1)
                    return alpha;

                if (score >= probCutBeta)
                {
                    if (!SwProbcutNoCorr)
                        update_correction_history(td, pos, static_eval, score, depth,
                                                  BOUND_LOWER);
                    if (SwProbcutHist)
                        update_capture_history(td, pos, move, history_bonus(probCutDepth + 1));
                    // The fail-high was only proven at probCutDepth plus the
                    // qsearch screen, so record the bound at that verified depth.
                    tt->store(pos, probCutDepth + 1, score, BOUND_LOWER, move,
                              raw_static_eval, ttPv);
                    if ((SwProbcutShallow || SwProbcutBlend) && !is_mate_score(score))
                        return score - (probCutBeta - beta);
                    return score;
                }
            }
        }
    }

    // Internal iterative reductions.
    // No usable TT move means ordering at this node is poor, so a full-depth
    // search would waste effort. Reduce one ply; the shallower search seeds the
    // TT with a move for the re-search. Placed after all eval-based pruning so
    // those see the true depth.
    if (!SwNoIir && !excludedNode && (ttMove == 0 || (SwIirTtDepth && ttDepth + TUNE_IIR_TT_GAP < depth) ||
                          (SwIirUpper && cutNode && ttFlag == BOUND_UPPER)) &&
        depth >= SEARCH_IIR_MIN_DEPTH && ((isPvNode && !SwIirNoPv) || cutNode || SwIirAll))
    {
        depth -= SEARCH_IIR_REDUCTION + (SwIirPvMore && isPvNode && ttMove == 0) +
                 (SwIirDeep && cutNode && ttMove == 0 && depth >= 9);
    }

    // The table already holds a fail-high far above beta from a search almost
    // as deep as this one would be.
    if (SwSmallProbcut && !excludedNode && !isPvNode && ttHit && ttDepth >= depth - 4 &&
        (ttFlag == BOUND_LOWER || ttFlag == BOUND_EXACT) && !is_mate_score(ttScore) &&
        !is_mate_score(beta) && ttScore >= beta + 220 && pos->fifty_move < 90)
        return beta + 220;

    // Does any move lead to a position that the table already knows is lost for the opponent?
    if (SwEtc && !excludedNode && !isPvNode && depth >= 7 && !is_mate_score(beta) && pos->fifty_move < 80)
    {
        LegalCollector collector{pos, legality, {}};
        MoveList list(LegalCollector::collect, &collector);
        generate_moves(pos, all_moves, list);
        for (const int move : collector.moves)
            tt->prefetch(approximate_child_key(pos, move));
        for (const int move : collector.moves)
        {
            pos->ply++;
            pos->repetition_index++;
            pos->repetition_table[pos->repetition_index] = pos->zobristKey;
            if (!make_move_known_legal(pos, move, all_moves, pos->ply))
            {
                pos->ply--;
                pos->repetition_index--;
                continue;
            }
            int childDepth = 0, childMove = 0, childScore = 0, childFlag = BOUND_NONE, childEval = no_hashmap_entry;
            bool childPv = false;
            const bool hit = !isRepetition(pos) &&
                             tt->probe(pos, childDepth, childMove, childScore, childFlag, childEval, childPv);
            unmake_move(pos, pos->ply);
            pos->ply--;
            pos->repetition_index--;
            if (hit && childDepth >= depth - 1 && (childFlag == BOUND_UPPER || childFlag == BOUND_EXACT) &&
                -childScore >= beta && !is_mate_score(childScore))
            {
                tt->store(pos, depth, -childScore, BOUND_LOWER, move, inCheck ? no_hashmap_entry : raw_static_eval, ttPv);
                return -childScore;
            }
        }
    }

    // Only quiet ordering and quiet history at this ply read the threats, so they
    // are computed here, after every pruning step that can return without them.
    node_threats();
    for (int back = 1; back <= SEARCH_CONTINUATION_HISTORY_PLIES; ++back)
        if (const int previousMove = previous_ply_move(td, pos->ply, back)) {
            const auto& table = continuation_table(td, back, previousMove);
            const char* own = reinterpret_cast<const char*>(&table[pos->colour_to_move == white ? P : p]);
            for (int line = 0; line < 12; ++line)
                __builtin_prefetch(own + 64 * line, 0, 3);
        }
    if (depth >= SEARCH_PREPARE_CHILDREN_MIN_DEPTH)
        nnue_prepare_children(pos);
    const bool nodeFollowPv = td->follow_pv_flag;
    MovePicker movePicker(pos, td, ttMove, nodeFollowPv, all_moves, legality);
    if (!inCheck)
        movePicker.use_signs(SwEvalOrder && depth >= TUNE_EVAL_ORDER_DEPTH, raw_static_eval);
    int moves_searched = 0;
    int move_count = 0;
    int stagedQuiets = 0;
    bool tableMoveSingular = false;
    // How much the evaluation has changed since our last turn.
    const int evalTrend = !inCheck && pos->ply >= 2 && td->static_eval_stack[pos->ply - 2] != no_hashmap_entry
        ? static_eval - td->static_eval_stack[pos->ply - 2] : 0;
    const bool useOdds = (SwOddsPrune || SwOddsLmr) && !inCheck;
    const int nodeCaptureOdds = SwOddsCap && !inCheck
        ? node_capture_odds(eval - alpha - 1, evalTrend, nodeContext.improving, nodeContext.opponentWorsening,
                            ttMove != 0, ttMove && !is_quiet_move(ttMove), depth) : 0;
    const int nodeOdds = useOdds ? node_odds(eval - alpha - 1, evalTrend, nodeContext.improving,
                                             nodeContext.opponentWorsening, ttMove && !is_quiet_move(ttMove))
                                 : 0;
    // Below these odds a quiet move is not worth this depth.
    const int leastOdds = -TUNE_ODDS_PRUNE - TUNE_ODDS_PRUNE_DEPTH * depth;
    const bool fewPieces = SwLmrEndgame &&
        count_bits(pos->occupancies[both] & ~(pos->piece_bitboards[P] | pos->piece_bitboards[p])) <= 6;
    FixedBuffer<int, MAX_GENERATED_MOVES> failed_quiet_moves;
    FixedBuffer<int, MAX_GENERATED_MOVES> failed_capture_moves;
    const int parentSide = pos->colour_to_move;
    const int parentPly = pos->ply;

    const int loopDepth = depth;    // an alpha raise lowers the depth further on
    PickedMove picked;
    while (movePicker.next(picked))
    {
        const int move = picked.move;
        if (move == excludedMove)
            continue;
        // A rook or a bishop is never worth more than a queen but for stalemates.
        if (SwSkipUnder && pos->ply && moves_searched > 0 &&
            (get_promoted_piece(move) % 6 == ROOK || get_promoted_piece(move) % 6 == BISHOP))
            continue;
        stagedQuiets += movePicker.in_quiet_stage();

        move_count++;
        // The exact prefetch after make_move comes too late to hide much of
        // the child's TT miss; this one starts the load before the pruning.
        tt->prefetch(approximate_child_key(pos, move));

        const bool quietMove = is_quiet_move(move);
        const bool captureMove = get_is_capture_move(move);
        bool givesCheck = false;
        bool givesCheckKnown = false;

        auto gives_check = [&]() {
            if (!givesCheckKnown) {
                givesCheck = !inCheck && move_gives_check(pos, move);
                givesCheckKnown = true;
            }
            return givesCheck;
        };

        const int history = quietMove
            ? quiet_history_score(td, parentSide, parentPly, move)
            : capture_history_score(td, pos, move);

        // Taking something valuable is worth looking at more deeply.
        const int victimCredit =
            SwLmrVictim && captureMove
                ? TUNE_VICTIM_CREDIT * piece_value(capture_history_victim(pos, move)) / 10 : 0;

        // Depth the reduced search would run at, which is what the shallow
        // pruning margins are calibrated against.
        const int historyDivisor = quietMove ? SEARCH_LMR_QUIET_HISTORY_DIVISOR
                                             : SEARCH_LMR_CAPTURE_HISTORY_DIVISOR;
        const int estimatedReduction = SwLmrFrac
            ? (lmr_fine_reduction(depth, move_count) + 1024 * !nodeContext.improving -
               std::clamp(1024 * history / historyDivisor, -1024 * SEARCH_LMR_HISTORY_CAP,
                          1024 * SEARCH_LMR_HISTORY_CAP)) / 1024
            : lmr_table_reduction(depth, SwLmrSearched ? moves_searched + 1 : move_count) + !nodeContext.improving -
              std::clamp(history / historyDivisor, -SEARCH_LMR_HISTORY_CAP,
                         SEARCH_LMR_HISTORY_CAP);
        const int lmrDepth = std::max(0, depth - estimatedReduction);

        int quietSee = picked.seeScore;
        bool quietSeeKnown = quietMove && picked.seeKnown;
        auto quiet_see = [&]() {
            if (!quietSeeKnown) {
                quietSee = static_exchange_eval(pos, move);
                quietSeeKnown = true;
            }
            return quietSee;
        };

        // The odds of this quiet move, first without its exchange.
        const bool moveOdds = useOdds && quietMove && moves_searched > 0;
        int odds = 0;
        if (moveOdds)
            odds = nodeOdds - 896 * kLog1000[std::min(move_count, 256)] / 1000 +
                   std::clamp(scaled_history(history + (200 - TUNE_FROM_TO) *
                                                            quiet_history_entry(td, parentSide, parentPly, move) / 100),
                              -50000, 30000) * 127 / 5000 + 926 * gives_check() +
                   532 * (move == td->killer_moves[0][parentPly] || move == td->killer_moves[1][parentPly]) +
                   601 * is_counter_move(td, parentPly, move);

        const bool captureOdds = SwOddsCap && !inCheck && captureMove && !get_promoted_piece(move) && moves_searched > 0;
        if (captureOdds)
        {
            const int see = std::clamp(picked.seeKnown ? picked.seeScore : static_exchange_eval(pos, move), -900, 900);
            odds = nodeCaptureOdds - 917 * kLog1000[std::min(move_count, 256)] / 1000 + scaled_history(history) * 717 / 10000 +
                   (see < 0 ? 1202 + see * 359 / 100 : see * 127 / 100) + 397 * gives_check() -
                   54 * piece_value(capture_history_victim(pos, move)) / 100;
        }

        if ((!excludedNode || SwExcludedPrune) && pos->ply && (!inCheck || SwPruneInCheck) && ourNonPawnMaterial &&
            moves_searched > 0 && !is_mate_score(bestScore) && (!SwNoPvPrune || !isPvNode))
        {
            // Late move pruning: stop generating quiets once the move count is
            // past what this depth can justify. The current move still runs.
            int quietLimit = late_move_pruning_count(depth, nodeContext.improving, ttPv);
            if (SwLmpEval && !inCheck && eval + 150 <= alpha)
                quietLimit = std::max(1, quietLimit * 3 / 4);
            if (SwLmpCut && cutNode)
                quietLimit = std::max(1, quietLimit * 3 / 4);
            if (SwOddsPrune && !inCheck
                    ? nodeOdds + 250 - 896 * kLog1000[std::min(move_count, 256)] / 1000 < leastOdds
                    : !SwNoLmp && move_count >= quietLimit && !(SwLmpHistory && quietMove && history > 4000))
            {
                movePicker.skip_quiets();
                if (SwLmpNow && quietMove && !gives_check())
                    continue;
            }
            const bool ownKiller = SwKillerSafe && quietMove && (move == td->killer_moves[0][parentPly] ||
                                                                 move == td->killer_moves[1][parentPly]);

            // Forcing moves (captures, and quiets that give check) are only
            // screened by the lenient SEE margin. A quiet sacrifice that checks
            // is exactly the kind of move the quiet margins would throw away.
            if (captureOdds)
            {
                if (odds < leastOdds)
                    continue;
            }
            else if (!quietMove || gives_check())
            {
                // A capture that loses material does not get the victim's value.
                if (SwBadCapFut && !inCheck && captureMove && picked.seeKnown && picked.seeScore < 0 &&
                    lmrDepth <= SEARCH_CAPTURE_FUTILITY_MAX_DEPTH &&
                    eval + 120 + 90 * lmrDepth <= alpha && !gives_check())
                    continue;

                if (!SwNoCapFut && !inCheck && captureMove && !get_promoted_piece(move) && !gives_check() &&
                    lmrDepth <= SEARCH_CAPTURE_FUTILITY_MAX_DEPTH &&
                    eval + (SwCapFutTight ? 160 + 120 * lmrDepth
                                          : SEARCH_CAPTURE_FUTILITY_BASE +
                                                SEARCH_CAPTURE_FUTILITY_DEPTH_FACTOR * lmrDepth) +
                        (SwCapFutSee && picked.seeKnown && picked.seeScore >= 0
                             ? picked.seeScore : piece_value(capture_history_victim(pos, move))) +
                        (SwCapFutHist ? history / 60 : 0) <= alpha)
                    continue;

                if (SwLmpBadCap && captureMove && picked.seeKnown && picked.seeScore < 0 &&
                    move_count >= late_move_pruning_count(depth, nodeContext.improving, ttPv) && !gives_check())
                    continue;

                if (SwCapHistPrune && !inCheck && captureMove && !get_promoted_piece(move) &&
                    depth <= 5 && history < -3000 * depth && !gives_check())
                    continue;

                if (!SwNoSeeCap && depth <= SEARCH_SEE_PRUNE_MAX_DEPTH)
                {
                    const int seeScore = picked.seeKnown
                        ? picked.seeScore
                        : static_exchange_eval(pos, move);
                    const int seeRecord = SwSeeCapHist && captureMove
                        ? std::clamp(history * TUNE_SEE_RECORD / 10000, -65 * depth, 65 * depth)
                        : 0;
                    if (seeScore < -(SwCheckSeeTight && quietMove ? 45 : SEARCH_SEE_PRUNE_CAPTURE_MARGIN) *
                                       (SwSeeCapLmr ? lmrDepth + 1 : depth) - seeRecord)
                        continue;
                }
            }
            else if (SwOddsPrune && moveOdds)
            {
                if (!ownKiller && (odds < leastOdds || odds + exchange_odds(quiet_see()) < leastOdds))
                    continue;
            }
            else if (!ownKiller)
            {
                const int futility = futility_margin(lmrDepth) + (SwFutCorr ? correctionSize / 2 : 0) +
                                     (SwFutHist ? std::clamp(history / 100, -100, 200) : 0) -
                                     (SwFutTrend && !nodeContext.improving ? 40 : 0);
                if (!SwNoFutility && !inCheck && lmrDepth <= SEARCH_FUTILITY_MAX_DEPTH &&
                    (SwFutStatic ? static_eval : eval) + futility <= alpha)
                {
                    // The bound this node reports may not claim less than what
                    // the skipped move was credited with.
                    if (SwFutilityBest && !is_mate_score(eval + futility))
                        bestScore = std::max(bestScore, std::min(alpha, eval + futility));
                    // Quiets after this one in the history-ordered stage score no
                    // better, so they would be pruned too. A killer or counter
                    // move says nothing about the quiets still to come.
                    if (movePicker.in_quiet_stage() && !SwFutKeep)
                        movePicker.skip_quiets();
                    continue;
                }

                if (!SwNoHistPrune && depth <= SEARCH_HISTORY_PRUNING_MAX_DEPTH &&
                    (SwHistPruneCont
                         ? continuation_history_score(td, parentPly, move) < -TUNE_CONT_PRUNE * depth
                         : history < -SEARCH_HISTORY_PRUNING_DEPTH_MARGIN * (SwHistPruneLmr ? lmrDepth + 1 : depth) *
                                         (SwHistPruneTrend && !nodeContext.improving ? 3 : 4) / 4))
                {
                    continue;
                }

                if (!SwNoSeeQuiet && depth <= SEARCH_SEE_PRUNE_MAX_DEPTH &&
                    quiet_see() <
                        -(SwSeeQuietTight ? 14 : SEARCH_SEE_PRUNE_QUIET_MARGIN) * lmrDepth * lmrDepth -
                            (SwSeeQuietHist ? std::clamp(history / 100, -100, 200) : 0))
                {
                    continue;
                }
            }
        }

        // Singular extensions
        int extension = 0;
        if (!excludedNode && pos->ply > 0 && move == ttMove && (!inCheck || SwSingularCheck) &&
            depth >= SEARCH_SINGULAR_EXTENSION_MIN_DEPTH + (ttPv && !SwNoSingularTtPv) - SwSingularEarly &&
            pos->ply < 2 * td->root_depth &&
            ttHit && ttDepth >= depth - SEARCH_SINGULAR_EXTENSION_DEPTH_MARGIN &&
            (ttFlag == BOUND_LOWER || (ttFlag == BOUND_EXACT && !SwSingularLower)) &&
            !is_mate_score(ttScore))
        {
            const int singularMargin = !SwSingularTight ? TUNE_SINGULAR_MARGIN * depth / 16
                                     : ttPv && !isPvNode ? 5 * depth / 4
                                                         : depth / 2;
            const int singularBeta =
                std::max(-SEARCH_INFINITY + 1,
                         ttScore - singularMargin - (SwSingularTtPv && ttPv && !isPvNode ? depth : 0));
            const int singularDepth = std::max(1, (depth - 1) * TUNE_SINGULAR_DEPTH / 100);

            const bool savedFollowPv = td->follow_pv_flag;
            const int savedPvLength = td->pv_length[pos->ply];
            // The singular re-search runs at this same ply and clobbers
            // td->pv_table[ply]. Only [ply, savedPvLength) is ever read after,
            // so save and restore just that slice.
            std::array<int, MAX_DEPTH> savedPvRow;
            for (int i = pos->ply; i < savedPvLength; ++i)
                savedPvRow[i] = td->pv_table[pos->ply][i];
            td->follow_pv_flag = false;
            td->singular_reply[pos->ply] = 0;

            const int singularScore = negamax_impl(pos, td, singularDepth,
                                                   singularBeta - 1, singularBeta,
                                                   cutNode, move);

            td->follow_pv_flag = savedFollowPv;
            td->pv_length[pos->ply] = savedPvLength;
            for (int i = pos->ply; i < savedPvLength; ++i)
                td->pv_table[pos->ply][i] = savedPvRow[i];

            if (stopped.load(std::memory_order_relaxed) == 1)
                return alpha;

            if (singularScore < singularBeta)
            {
                extension = 1;
                tableMoveSingular = true;
                // Failing far below singular beta means the TT move is the only
                // move here by a wide margin, so spend a second ply on it.
                const int doubleMargin = SEARCH_SINGULAR_DOUBLE_MARGIN +
                                         (SwSingularQuiet ? (quietMove ? -8 : 12) : 0) -
                                         (SwSingularCorr ? correctionSize / 4 : 0) -
                                         (SwSingularTtHist ? td->table_move_history * 10 / SEARCH_HISTORY_MAX : 0);
                if (SwSingularBonus && quietMove)
                    update_quiet_history(td, parentSide, parentPly, move,
                                         history_bonus(singularDepth) * TUNE_SINGULAR_BONUS / 100);
                if (!SwNoDouble && !isPvNode && singularScore < singularBeta - doubleMargin)
                    extension = 2;
                if (SwSingularPvDouble && isPvNode &&
                    singularScore < singularBeta - 3 * SEARCH_SINGULAR_DOUBLE_MARGIN)
                    extension = 2;
                if (SwTriple && !isPvNode && quietMove && singularScore < singularBeta - 45)
                    extension = 3;
            }
            else if (SwMulticutScore && singularScore >= beta && !is_mate_score(singularScore))
                return SwMulticutBlend ? (singularScore * singularDepth + beta) / (singularDepth + 1) : singularScore;
            // Multi-cut: some move other than the TT move already reaches
            // singularBeta, and the TT move is worth at least ttScore. Two moves
            // at or above beta is enough to cut without searching anything else.
            else if (!SwNoMulticutBeta && singularBeta >= beta && !is_mate_score(singularBeta))
                return singularBeta;
            // The TT move is not singular and the table already proves a
            // fail-high, so other moves are likely just as good.
            else if (SwNoNegExt)
                extension = 0;
            else if (SwSingularNeg3 && ttScore >= beta)
                extension = -3;
            else if (SwSingularCutOne && ttScore < beta && cutNode)
                extension = -1;
            else if (ttScore >= beta || cutNode)
                extension = -SEARCH_SINGULAR_NEGATIVE_EXTENSION;
            // Another move did nearly as well: try it before the others.
            if (SwSecondMove && singularScore >= singularBeta)
                movePicker.try_next(td->singular_reply[pos->ply]);
        }
        // Too shallow for a singular search, but the static eval calls the table
        // move's score a surprise.
        if (SwLdse && extension == 0 && !excludedNode && pos->ply > 0 && move == ttMove && !inCheck &&
            depth >= 3 && depth < SEARCH_SINGULAR_EXTENSION_MIN_DEPTH + ttPv - SwSingularEarly &&
            ttHit && ttFlag == BOUND_LOWER && ttDepth >= depth - 3 && !is_mate_score(ttScore) &&
            static_eval <= alpha - TUNE_SURPRISE_MARGIN && pos->ply < 2 * td->root_depth)
            extension = 1;
        const bool losingQuiet = SwLmrBadSee && quietMove && moves_searched > 0 &&
                                 depth >= SEARCH_LMR_MIN_DEPTH && quiet_see() < 0;
        // The main line takes back: see the exchange out.
        if (SwRecapture && extension == 0 && isPvNode && captureMove && move_count == 1 && previousMove &&
            get_is_capture_move(previousMove) && get_move_target(previousMove) == get_move_target(move) &&
            pos->ply < 2 * td->root_depth)
            extension = 1;
        if (extension == 0 && pos->ply < 2 * td->root_depth)
        {
            // A forced reply costs nothing to follow.
            if (SwOneReply && inCheck && moves_searched == 0 && pos->ply > 0 && !excludedNode &&
                has_single_reply(pos, legality))
                extension = 1;
            else if (SwGoodCheckExt && isPvNode && gives_check() &&
                     (picked.seeKnown ? picked.seeScore : static_exchange_eval(pos, move)) >= 0)
                extension = 1;
            else if (SwPawnEndExt && captureMove && !get_promoted_piece(move) &&
                     capture_history_victim(pos, move) % 6 != PAWN &&
                     count_bits(pos->occupancies[both] &
                                ~(pos->piece_bitboards[P] | pos->piece_bitboards[p] |
                                  pos->piece_bitboards[K] | pos->piece_bitboards[k])) == 1)
                extension = 1;
        }
        const bool passedPush = SwLmrPassed && quietMove && is_passed_push(pos, move);
        if (moveOdds)
            odds += exchange_odds(quiet_see());

        pos->ply++;
        pos->repetition_index++;
        pos->repetition_table[pos->repetition_index] = pos->zobristKey;

        if (!make_move_known_legal(pos, move, all_moves, pos->ply))
        {
            pos->ply--;
            pos->repetition_index--;
            continue;
        }
        tt->prefetch(pos->zobristKey);
        td->ply_moves[parentPly] = move;
        td->move_count_stack[parentPly] = move_count;
        td->history_stack[parentPly] = quietMove ? history : 0;
        prefetch_corrections(td, pos);
        int childDepth = depth - 1 + extension;
        if (SwSingularDepthUp && extension > 0 && depth < MAX_DEPTH - 1)
            ++depth;
        // The main line does not end in quiescence where the table knows more.
        if (SwPvTtNoQs && isPvNode && move == ttMove && ttDepth > 1 && td->root_depth > 8)
            childDepth = std::max(childDepth, 1);

        // Root only: this move's subtree cost, for the time manager's node
        // effort term.
        const long long rootNodesBefore = parentPly == 0 ? td->nodes : 0;

        auto search_child = [&](int searchDepth, int childAlpha, int childBeta, bool childCut) {
            const bool savedFollowPv = td->follow_pv_flag;
            td->follow_pv_flag = nodeFollowPv && td->pv_table[0][parentPly] == move;
            const int childScore = -negamax_impl(pos, td, searchDepth, childAlpha,
                                                 childBeta, childCut, 0);
            td->follow_pv_flag = savedFollowPv;
            return childScore;
        };

        // Principal variation search with late move reductions
        if (moves_searched == 0)
        {
            // Everything speaks against a cut node's first move but its place.
            const bool doubtful = SwFirstReduce && !isPvNode && extension == 0 && depth >= 4 && parentPly > 0 &&
                late_move_reduction(depth, 1, false, ttPv, false, false, captureMove, history + victimCredit,
                                    nodeContext, ttMove == 0) >= 4;
            score = search_child(childDepth - doubtful, -beta, -alpha, isPvNode ? false : !cutNode);
        }
        else
        {
            // Depth the first (null-window) pass ran at, and whether it ran at
            // all. Both feed the re-search guard below.
            int firstPassDepth = childDepth;
            bool firstPassSearched = true;

            const int lmrFirstMove = SEARCH_LMR_FIRST_MOVE +
                                     (parentPly == 0 && !SwRootLmr ? SEARCH_LMR_ROOT_EXTRA_MOVES : 0) + SwLmrFirstTwo;

            if (moves_searched >= lmrFirstMove && depth >= SEARCH_LMR_MIN_DEPTH)
            {
                const bool childInCheck = is_square_under_attack(
                    pos,
                    (pos->colour_to_move == white ?
                        get_lsb_index(pos->piece_bitboards[K]) :
                        get_lsb_index(pos->piece_bitboards[k])),
                    pos->colour_to_move ^ 1);
                const bool counterMove =
                    !SwNoCounter && !SwNoLmrCounter && quietMove && is_counter_move(td, parentPly, move);

                int extra = 0;
                if (SwLmrTtCapture && ttMove && !is_quiet_move(ttMove))
                    ++extra;
                if (SwLmrCutoffs && td->cutoff_count[parentPly + 1] > TUNE_CUTOFFS)
                    ++extra;
                if (SwLmrTtPv && ttPv)
                    --extra;
                if (SwLmrTtPvGood && ttPv && ttHit && ttDepth >= depth)
                    --extra;
                if (SwLmrNoTtMove && cutNode && !ttMove)
                    ++extra;
                if (SwLmrCorr && correctionSize > 120)
                    --extra;
                if (SwLmrEvalGap && quietMove && !inCheck && eval + 200 <= alpha)
                    ++extra;
                if (SwLmrKiller && quietMove &&
                    (move == td->killer_moves[0][parentPly] || move == td->killer_moves[1][parentPly]))
                    --extra;
                if (SwLmrTtFail && !isPvNode && ttHit && ttFlag == BOUND_UPPER && ttScore <= alpha)
                    ++extra;
                if (SwLmrTtScore && ttPv && ttHit && ttFlag != BOUND_UPPER && ttScore > alpha)
                    --extra;
                if (SwLmrDelta && isPvNode && 4 * (beta - alpha) < td->root_delta)
                    ++extra;
                if (losingQuiet)
                    ++extra;
                if (SwLmrCapture && captureMove && picked.seeKnown && picked.seeScore >= 0)
                    --extra;
                if (SwLmrAllNode && !cutNode && !isPvNode && depth >= 6)
                    ++extra;
                if (SwLmrCutMore && cutNode)
                    ++extra;
                if (SwLmrInCheck && inCheck)
                    --extra;
                if (passedPush)
                    --extra;
                if (SwLmrEscape && quietMove && escapes_threat(td, parentPly, move))
                    --extra;
                if (SwLmrSingular && tableMoveSingular)
                    ++extra;
                if (SwLmrParentCount && previousMove && td->move_count_stack[parentPly - 1] > 10)
                    --extra;
                if (SwLmrBadCap && captureMove && picked.seeKnown && picked.seeScore < 0)
                    ++extra;
                if (SwLmrHighEval && cutNode && !inCheck && eval >= beta + TUNE_HIGH_EVAL)
                    ++extra;
                if (SwLmrOppWorse && !isPvNode && nodeContext.opponentWorsening)
                    ++extra;
                if (SwLmrUndo && quietMove && undoes_last_move(td, parentPly, move))
                    ++extra;
                if (fewPieces)
                    --extra;
                if (SwLmrFirstQuiet && stagedQuiets == 1 && movePicker.in_quiet_stage())
                    --extra;
                if (SwLmrDeepPly && parentPly > td->root_depth)
                    ++extra;
                if (SwNmpFail && nullFailed)
                    --extra;
                if (SwLmrRaised && hashFlag == BOUND_EXACT)
                    ++extra;
                if (SwLmrTrend)
                    extra += (evalTrend < -60) - (evalTrend > 60);
                if (SwLmrKillerMore && quietMove && move == td->killer_moves[0][parentPly])
                    --extra;
                if (SwLmrHistDiff && quietMove && previousQuiet)
                {
                    const int theirs = td->history_stack[parentPly - 1];
                    extra += (history < 0 && theirs >= 0) - (history >= 0 && theirs < 0);
                }

                if (SwLmrSwing && quietMove && !inCheck && !childInCheck)
                {
                    // The child needs its evaluation anyway.
                    const int swing = std::clamp(-evaluate(pos) - raw_static_eval, -300, 300);
                    if (SwOddsLmr)
                        odds += (swing + 134) * 88 / 10;
                    else
                        extra -= std::clamp((swing + 125) * TUNE_LMR_SWING / 10000, -3, 3);
                }

                int reduction =
                    late_move_reduction(depth, SwLmrSearched ? moves_searched + 1 : move_count, isPvNode, ttPv, counterMove,
                                        childInCheck, captureMove, history + victimCredit,
                                        nodeContext, extra);
                if ((SwOddsLmr && moveOdds) || captureOdds)
                {
                    // The better the odds, the deeper the first look.
                    const int logDepth = kLog1000[std::min(depth, 256)];
                    const int fine = TUNE_ODDS_LMR_BASE * 10 + 1780 * logDepth / 1000 -
                                     TUNE_ODDS_LMR * (odds + 2300 + 1050 * logDepth / 1000) / 100 +
                                     1000 * (extra + (SwLmrKiller && (move == td->killer_moves[0][parentPly] ||
                                                                      move == td->killer_moves[1][parentPly])) +
                                             (cutNode ? SEARCH_LMR_CUT_NODE_REDUCTION - ttPv : 0) - isPvNode);
                    reduction = std::clamp(fine / 1000, 0, std::max(0, depth - 1));
                }
                firstPassDepth = std::max(SwLmrZeroAll || (SwLmrZero && !isPvNode && !ttPv) ? 0 : 1, childDepth - reduction);
                td->reduction_stack[parentPly] = childDepth - firstPassDepth;
                score = search_child(firstPassDepth, -alpha - 1, -alpha, true);
                td->reduction_stack[parentPly] = 0;
                if (SwLmrLowMalus && quietMove && score <= alpha)
                    update_history_entry(quiet_history_entry(td, parentSide, parentPly, move), -history_bonus(depth) / 8);
            }
            else
            {
                score = alpha + 1;
                firstPassSearched = false;
            }

            if (score > alpha)
            {
                // Re-search at full depth unless the first pass already was that
                // search (reduction 0, or no first pass), in which case repeating
                // it would re-walk an identical subtree for an identical answer.
                if (SwDeeper && firstPassSearched && firstPassDepth < childDepth)
                {
                    // How clearly the reduced search beat the best score so far
                    // decides how much the confirmation is worth.
                    if (!SwNoDeeperUp && score > bestScore + TUNE_DEEPER_MARGIN + childDepth)
                        ++childDepth;
                    else if (!SwNoShallower && score < bestScore + TUNE_SHALLOWER_MARGIN)
                        --childDepth;
                }
                if (!firstPassSearched || firstPassDepth < childDepth)
                {
                    score = search_child(childDepth, -alpha - 1, -alpha, !cutNode);
                    if (SwLmrContHist && quietMove && firstPassSearched)
                        update_continuation_history(td, parentPly, move,
                                                    SwLmrContSign && score <= alpha ? -TUNE_LMR_CONT * 2 / 3
                                                                                    : TUNE_LMR_CONT);
                    if (SwLmrMainHist && quietMove && firstPassSearched)
                        update_history_entry(quiet_history_entry(td, parentSide, parentPly, move),
                                             SwLmrContSign && score <= alpha ? -TUNE_LMR_CONT / 3 : TUNE_LMR_CONT / 2);
                }

                if (score > alpha && score < beta)
                    score = search_child(childDepth, -beta, -alpha, false);
            }
        }

        unmake_move(pos, pos->ply);
        pos->ply--;
        pos->repetition_index--;
        moves_searched++;

        // Before the abort check: a move cut short still cost what it cost.
        if (parentPly == 0)
            td->addRootNodes(move, td->nodes - rootNodesBefore);

        if (stopped.load(std::memory_order_relaxed) == 1)
            return alpha;

        if (pos->ply == 0)
        {
            const int rootBound = score > alpha ? (score >= beta ? BOUND_LOWER : BOUND_EXACT)
                                                : BOUND_UPPER;
            td->recordRootMove(move, rootBound);
        }

        if (score > bestScore)
        {
            bestScore = score;
            bestMove = move;

            if (score > alpha)
            {
                hashFlag = BOUND_EXACT;
                alpha = score;

                td->pv_table[pos->ply][pos->ply] = move;
                for (int nextPly = pos->ply + 1; nextPly < td->pv_length[pos->ply + 1]; nextPly++)
                    td->pv_table[pos->ply][nextPly] = td->pv_table[pos->ply + 1][nextPly];
                td->pv_length[pos->ply] = std::max(td->pv_length[pos->ply + 1], pos->ply + 1);

                if (score >= beta)
                {
                    hashFlag = BOUND_LOWER;
                    td->cutoff_count[pos->ply] += extension < 2 || isPvNode;
                    td->cutoff_move[pos->ply] = move;
                    break;
                }

                // One move has already improved the node: the others need less.
                if (SwAlphaRaise && depth > TUNE_ALPHA_RAISE && depth < TUNE_ALPHA_RAISE_MAX && !is_mate_score(score))
                    depth -= TUNE_ALPHA_RAISE;
            }
        }

        if (move != bestMove)
        {
            if (quietMove)
                failed_quiet_moves.push_back(move);
            else if (captureMove)
                failed_capture_moves.push_back(move);
        }
    } // end of move loop

    if (moves_searched == 0)
    {
        if (excludedNode)
            return alpha;

        // Pruning is gated on moves_searched > 0, so it never fires before a
        // legal move has been searched; reaching zero here is a real terminal.
        return inCheck ? -mateVal + pos->ply : 0;
    }

    const int searchedScore = bestScore;
    if (SwFailHighBlend && bestScore >= beta && !is_mate_score(bestScore) && !is_mate_score(beta))
        bestScore = (bestScore * depth * 100 + beta * TUNE_HIGH_BLEND) / (depth * 100 + TUNE_HIGH_BLEND);

    if (excludedNode)
    {
        td->singular_reply[parentPly] = hashFlag == BOUND_LOWER ? bestMove : 0;
        if (!SwSingularHist || hashFlag != BOUND_LOWER)
            return bestScore;
    }
    const int creditPercent = excludedNode ? TUNE_SINGULAR_CREDIT : 100;

    // One bonus for the move that caused the cutoff, one malus for every move
    // that was tried and failed. Applying a bonus at each alpha raise instead
    // would reward moves that were later beaten.
    if ((hashFlag == BOUND_LOWER || (SwExactBonus && hashFlag == BOUND_EXACT)) && bestMove)
    {
        const int bonusDepth = (SwBonusFull ? loopDepth : depth) + (SwHighFailBonus && bestScore > beta + 50) +
                               (SwBonusEval && !inCheck && static_eval < beta - 50);
        const int bonus = history_bonus(bonusDepth) * (SwBonusTt && bestMove == ttMove ? 5 : 4) /
                          (SwBonusFirst && moves_searched == 1 ? 8 : 4) * creditPercent / 100;
        if (SwSingularTtHist && ttMove && !excludedNode)
            update_history_entry(td->table_move_history, bestMove == ttMove ? 1600 : -1700);
        // The table move was tried first, in place of the move that works.
        if (SwTtMoveMalus && ttMove && bestMove != ttMove && !excludedNode && is_quiet_move(ttMove))
            update_quiet_history(td, parentSide, parentPly, ttMove,
                                 -history_malus(bonusDepth) * TUNE_TT_MOVE_MALUS / 100);
        if (is_quiet_move(bestMove))
        {
            if (!SwNoDepthOneHist || depth > 1)
            {
            update_quiet_history(td, parentSide, parentPly, bestMove,
                                 SwBonusCount ? bonus * (16 + std::min<int>(failed_quiet_moves.size(), 8)) / 16
                                              : bonus);
            penalize_quiet_history(td, parentSide, parentPly, failed_quiet_moves, bonusDepth);
            }

            // Shift only a different move down, or both slots end up holding
            // the same killer and the second one is wasted.
            if (hashFlag == BOUND_LOWER && td->killer_moves[0][parentPly] != bestMove)
            {
                td->killer_moves[1][parentPly] = td->killer_moves[0][parentPly];
                td->killer_moves[0][parentPly] = bestMove;
            }
            if (hashFlag == BOUND_LOWER)
                update_counter_move(td, parentPly, bestMove);
        }
        else
        {
            update_capture_history(td, pos, bestMove, bonus * TUNE_CAPTURE_BONUS / 100);
            if (SwMalusAll)
                penalize_quiet_history(td, parentSide, parentPly, failed_quiet_moves, bonusDepth);
        }
        penalize_capture_history(td, pos, failed_capture_moves, bonusDepth);

        // A quiet the opponent tried early and that is refuted here.
        if (SwPrevMalus && previousQuiet && td->move_count_stack[parentPly - 1] <= 2)
            update_continuation_history(td, parentPly - 1, previousMove,
                                        -history_malus(depth) * 5 / 8);
    }
    else if (SwFailLowBonus && hashFlag == BOUND_UPPER && previousQuiet && !(SwFailLowDeep && depth < 2))
    {
        // Nothing here answers the opponent's quiet move: it was a good one.
        const int weight = 1 + (depth > TUNE_FAIL_LOW_DEPTH) +
                           (td->move_count_stack[parentPly - 1] > TUNE_FAIL_LOW_COUNT) +
                           (!inCheck && bestScore <= static_eval - TUNE_FAIL_LOW_EVAL) +
                           (!td->in_check_stack[parentPly - 1] &&
                            td->static_eval_stack[parentPly - 1] != no_hashmap_entry &&
                            bestScore <= -td->static_eval_stack[parentPly - 1] - TUNE_FAIL_LOW_PREVIOUS);
        const int bonus = history_bonus(depth) * weight / (SwFailLowBig ? 1 : 2) * TUNE_FAIL_LOW / 100;
        update_history_entry(quiet_history_entry(td, parentSide ^ 1, parentPly - 1, previousMove),
                             bonus * TUNE_FAIL_LOW_MAIN / 100);
        update_pawn_history(td, parentPly - 1, previousMove, bonus);
        update_continuation_history(td, parentPly - 1, previousMove, bonus);
    }

    else if (SwFailLowCap && hashFlag == BOUND_UPPER && previousMove &&
             pos->undo_stack[parentPly].captured_piece >= 0)
    {
        update_history_entry(td->capture_history[get_move_piece(previousMove)][get_move_target(previousMove)]
                                                [pos->undo_stack[parentPly].captured_piece],
                             history_bonus(depth) * 3 / 4);
    }

    // Every quiet move tried here failed.
    if (SwAllMalus && hashFlag == BOUND_UPPER)
        for (const int move : failed_quiet_moves)
            update_history_entry(quiet_history_entry(td, parentSide, parentPly, move), -history_malus(depth) / 10);

    if (excludedNode)
        return bestScore;

    if (SwFailLowNoMove && hashFlag == BOUND_UPPER)
        bestMove = 0;

    // Correction history learns the gap between the adjusted static eval and
    // what the search actually found. A capture best move says more about
    // material than about the evaluation, so it teaches nothing here.
    if (!inCheck && (SwCorrCap || !(bestMove && get_is_capture_move(bestMove))))
        update_correction_history(td, pos, static_eval, SwCorrRaw ? searchedScore : bestScore, depth, hashFlag);

    // On a fail-low bestScore is below alpha and is the real upper bound on this
    // node; returning alpha instead would tell the aspiration loop nothing about
    // how far the search actually failed.
    const bool storePv = ttPv || (SwTtPvFailLow && hashFlag == BOUND_UPPER && parentPly > 0 &&
                                  td->tt_pv_stack[parentPly - 1]);
    tt->store(pos, SwStoreFull ? loopDepth : depth, bestScore, hashFlag, bestMove,
              inCheck ? no_hashmap_entry : raw_static_eval, storePv);
    return bestScore;
}

} // namespace

bool side_to_move_in_check(const thrawn::Position* pos) {
    const uint64_t king = pos->piece_bitboards[pos->colour_to_move == white ? K : k];
    return is_square_under_attack(pos, get_lsb_index(king), pos->colour_to_move ^ 1);
}

int see_value(thrawn::Position* pos, int move) {
    return static_exchange_eval(pos, move);
}

int quiescence(thrawn::Position* pos, ThreadData* td,
               int alpha, int beta)
{
    const bool tryChecks = td->quiescence_entry;
    td->quiescence_entry = false;
    if (stopped.load(std::memory_order_relaxed) == 1)
        return alpha;

    if (td->thread_id == 0 && --td->check_counter <= 0)
    {
        td->check_counter = NODE_COUNTER_BATCH;
        communicate();
        if (stopped.load(std::memory_order_relaxed) == 1)
            return alpha;
    }

    if (SwCuckoo && pos->ply && alpha < 0 && upcoming_repetition(pos))
    {
        alpha = draw_score(td);
        if (alpha >= beta)
            return alpha;
    }
    if (pos->ply && isRepetition(pos))
        return 0;
    if (pos->fifty_move >= 100)
        return fifty_move_score(pos);

    if (pos->ply)
    {
        alpha = std::max(alpha, -mateVal + pos->ply);
        beta = std::min(beta, mateVal - pos->ply - 1);
        if (alpha >= beta)
            return alpha;
    }

    count_node(td);

    const LegalityContext legality = make_legality_context(pos);
    const bool inCheck = legality.checkers != 0ULL;

    if (pos->ply >= MAX_DEPTH - 1)
        return inCheck ? -mateVal + pos->ply : evaluate(pos);

    const int oldAlpha = alpha;
    const bool isPvNode = ((beta - alpha) > 1);

    int ttDepth = 0;
    int ttMove = 0;
    int ttFlag = BOUND_NONE;
    int ttScore = 0;
    int ttStaticEval = no_hashmap_entry;
    bool ttWasPv = false;
    const bool ttHit = tt->probe(pos, ttDepth, ttMove, ttScore, ttFlag, ttStaticEval, ttWasPv);
    // Qsearch only carries an existing PV marking forward; it never creates one,
    // or every capture sequence off a PV node would be marked.
    const bool ttPv = ttHit && ttWasPv;
    if (ttHit && !isPvNode && pos->fifty_move < 90 &&
        (ttFlag == BOUND_EXACT ||
         (ttFlag == BOUND_LOWER && ttScore >= beta) ||
         (ttFlag == BOUND_UPPER && ttScore <= alpha)))
    {
        if (SwTtCutBlend && ttScore >= beta && !is_mate_score(ttScore) && !is_mate_score(beta))
            return (3 * ttScore + beta) / 4;
        return ttScore;
    }

    int raw_static_eval = no_hashmap_entry;
    int static_eval = 0;
    // Not `alpha`: the stand pat is a real lower bound on this node, and when
    // it sits below alpha the node still has to report how far below.
    int bestScore = -SEARCH_INFINITY;

    if (!inCheck)
    {
        raw_static_eval = evaluate_static(pos, ttStaticEval, ttHit);
        if (SwCorrThreat)
            set_threats(td, pos);
        static_eval = corrected_static_eval(pos, raw_static_eval, correction_value(td, pos) +
                                                                 td->optimism[pos->colour_to_move]);
        bestScore = static_eval;
        td->static_eval_stack[pos->ply] = static_eval;
        td->in_check_stack[pos->ply] = false;

        // A TT score whose bound points the right way is a better stand pat.
        if (ttHit && ttFlag != BOUND_NONE && !is_mate_score(ttScore) &&
            (ttFlag == BOUND_EXACT ||
             (ttFlag == BOUND_LOWER && ttScore > bestScore) ||
             (ttFlag == BOUND_UPPER && ttScore < bestScore)))
        {
            bestScore = ttScore;
        }

        if (bestScore >= beta)
        {
            // Stand pat is only an estimate; meeting beta halfway keeps the
            // fail-soft bound from overshooting on a noisy eval.
            if (!is_mate_score(bestScore))
                bestScore = (bestScore * TUNE_STAND_PAT_BLEND + beta * (100 - TUNE_STAND_PAT_BLEND)) / 100;
            tt->store(pos, 0, bestScore, BOUND_LOWER, 0, raw_static_eval, ttPv);
            return bestScore;
        }

        if (bestScore > alpha)
            alpha = bestScore;
    }
    else
    {
        td->static_eval_stack[pos->ply] =
            pos->ply >= 2 ? td->static_eval_stack[pos->ply - 2] : no_hashmap_entry;
        td->in_check_stack[pos->ply] = true;
    }

    const int deltaEval = SwQsDeltaTt && !inCheck ? bestScore : static_eval;
    const int move_type = inCheck ? all_moves : only_captures;
    // Evasions include quiets, and their ordering reads this ply's threats.
    if (inCheck)
        set_threats(td, pos);
    MovePicker movePicker(pos, td, ttMove, false, move_type, legality);
    const bool useOdds = SwOddsQs && !inCheck && !is_mate_score(alpha);
    const int qsMove = previous_ply_move(td, pos->ply);
    const int nodeOdds = useOdds
        ? node_quiescence_odds(alpha - deltaEval, ttMove != 0, ttPv, ttFlag, ttHit, count_bits(pos->occupancies[both]),
                               qsMove && is_quiet_move(qsMove)) + 24 * std::min(td->qs_depth, 8) : 0;

    int valid_moves = 0;
    int bestMove = 0;
    int tried = 0;
    FixedBuffer<int, 32> failedCaptures;
    const int previousMove = previous_ply_move(td, pos->ply);
    const int previousTarget = previousMove ? get_move_target(previousMove) : null_sq;

    PickedMove picked;
    while (movePicker.next(picked))
    {
        const int move = picked.move;
        if (SwSkipUnder && !inCheck && get_promoted_piece(move) && get_promoted_piece(move) % 6 != QUEEN)
            continue;
        // A long exchange only goes on where it started.
        if (SwQsDeep && !inCheck && td->qs_depth >= 6 && get_move_target(move) != previousTarget &&
            !get_promoted_piece(move))
            continue;
        tt->prefetch(approximate_child_key(pos, move));
        ++tried;

        // One reply that holds is enough to leave the quiet evasions out.
        if (SwQsEvasion && inCheck && valid_moves > 0 && bestScore > -mateScore)
        {
            movePicker.skip_quiets();
            if (is_quiet_move(move))
                continue;
        }

        if (!inCheck && (SwQsMoveCount || SwQsFutility) && !get_promoted_piece(move) &&
            bestScore > -mateScore && get_move_target(move) != previousTarget &&
            !move_gives_check(pos, move))
        {
            if (SwQsMoveCount && tried > 2)
                continue;
            if (SwQsFutility)
            {
                const int base = (SwQsFutTt ? deltaEval : static_eval) + SEARCH_QSEARCH_DELTA_MARGIN;
                const int most = base + qsearch_move_gain_upper_bound(pos, move);
                if (most <= alpha)
                {
                    bestScore = std::max(bestScore, most);
                    continue;
                }
                const int exchange = picked.seeKnown ? picked.seeScore
                                                     : static_exchange_eval(pos, move);
                if (base + exchange <= alpha)
                {
                    bestScore = std::max(bestScore, std::min(alpha, base));
                    continue;
                }
            }
        }

        if (useOdds && !get_promoted_piece(move) && !is_mate_score(bestScore) && !(SwQsTtMove && move == ttMove))
        {
            const int gap = std::clamp(alpha - deltaEval, 0, 1500);
            const int see = std::clamp(picked.seeKnown ? picked.seeScore : static_exchange_eval(pos, move), -900, 900);
            const int odds = nodeOdds - 22 * piece_value(capture_history_victim(pos, move)) / 100 - 144 * see / 100 -
                             1084 * (see < 0) + 634 * std::clamp(see - gap, -800, 500) / 100 - 76 * (see < gap) +
                             scaled_history(capture_history_score(td, pos, move)) * 807 / 10000 +
                             875 * (get_move_target(move) == previousTarget) + 1465 * (move == ttMove) -
                             1016 * kLog1000[std::min(tried, 256)] / 1000 +
                             49 * piece_value(get_move_piece(move)) / 100 + TUNE_ODDS_QS;
            if (odds < 0 && (odds + 868 < 0 || !move_gives_check(pos, move)))
                continue;
        }
        else if (!inCheck && !get_promoted_piece(move) && !is_mate_score(bestScore) && !(SwQsTtMove && move == ttMove))
        {
            const int seeScore = picked.seeKnown
                ? picked.seeScore
                : static_exchange_eval(pos, move);
            const bool deltaPruned = !SwNoQsDelta &&
                !(SwQsFutility && get_move_target(move) == previousTarget) &&
                (qsearch_delta_prune(pos, move, deltaEval, alpha) ||
                 (SwQsDeltaSee && !is_mate_score(alpha) &&
                  deltaEval + seeScore + SEARCH_QSEARCH_DELTA_MARGIN <= alpha));
            const bool seePruned = !SwNoQsSee && seeScore < SEARCH_QSEARCH_SEE_MARGIN;

            if ((deltaPruned || seePruned) && ((SwQsCheckSee && seePruned) || !move_gives_check(pos, move)))
                continue;
        }

        const int parentPly = pos->ply;
        pos->ply++;
        pos->repetition_index++;
        pos->repetition_table[pos->repetition_index] = pos->zobristKey;

        if (!make_move_known_legal(pos, move, move_type, pos->ply))
        {
            pos->ply--;
            pos->repetition_index--;
            continue;
        }
        tt->prefetch(pos->zobristKey);
        valid_moves++;
        td->ply_moves[parentPly] = move;
        prefetch_corrections(td, pos);

        ++td->qs_depth;
        const int score = -quiescence(pos, td, -beta, -alpha);
        --td->qs_depth;

        unmake_move(pos, pos->ply);
        pos->ply--;
        pos->repetition_index--;

        if (stopped.load(std::memory_order_relaxed) == 1)
            return alpha;

        if (score > bestScore)
        {
            bestScore = score;
            bestMove = move;

            if (score > alpha)
            {
                alpha = score;

                if (score >= beta)
                {
                    if (SwQsBlend && !is_mate_score(bestScore))
                        bestScore = (bestScore + beta) / 2;
                    if (SwQsEvasionHist && inCheck && is_quiet_move(move))
                        update_quiet_history(td, pos->colour_to_move, pos->ply, move, history_bonus(1));
                    if (SwQsCapHist && get_is_capture_move(move))
                    {
                        update_capture_history(td, pos, move, history_bonus(1) * TUNE_QS_CAPTURE / 100);
                        penalize_capture_history(td, pos, failedCaptures, 1, TUNE_QS_CAPTURE);
                    }
                    tt->store(pos, 0, bestScore, BOUND_LOWER, bestMove,
                              inCheck ? no_hashmap_entry : raw_static_eval, ttPv);
                    return bestScore;
                }
            }
        }
        if (SwQsCapHist && get_is_capture_move(move))
            failedCaptures.push_back(move);
    }

    // The first ply of quiescence also looks at the quiet moves that give check.
    if (tryChecks && !inCheck && !is_mate_score(alpha))
    {
        LegalCollector collector{pos, legality, {}};
        MoveList list(LegalCollector::collect, &collector);
        generate_moves(pos, only_quiets, list);
        for (const int move : collector.moves)
        {
            if (!move_gives_check(pos, move) || static_exchange_eval(pos, move) < 0)
                continue;
            const int parentPly = pos->ply;
            pos->ply++;
            pos->repetition_index++;
            pos->repetition_table[pos->repetition_index] = pos->zobristKey;
            if (!make_move_known_legal(pos, move, all_moves, pos->ply))
            {
                pos->ply--;
                pos->repetition_index--;
                continue;
            }
            tt->prefetch(pos->zobristKey);
            td->ply_moves[parentPly] = move;
            prefetch_corrections(td, pos);
            const int score = -quiescence(pos, td, -beta, -alpha);
            unmake_move(pos, pos->ply);
            pos->ply--;
            pos->repetition_index--;
            if (stopped.load(std::memory_order_relaxed) == 1)
                return alpha;
            if (score > bestScore)
            {
                bestScore = score;
                bestMove = move;
                if (score > alpha)
                    alpha = score;
                if (score >= beta)
                {
                    tt->store(pos, 0, bestScore, BOUND_LOWER, bestMove, raw_static_eval, ttPv);
                    return bestScore;
                }
            }
        }
    }

    if (inCheck && valid_moves == 0)
    {
        const int mate = -mateVal + pos->ply;
        tt->store(pos, 0, mate, BOUND_EXACT, 0, no_hashmap_entry, ttPv);
        return mate;
    }

    tt->store(pos, 0, bestScore, bestScore > oldAlpha ? BOUND_EXACT : BOUND_UPPER,
              bestMove, inCheck ? no_hashmap_entry : raw_static_eval, ttPv);
    return bestScore;
}

// repetition check
int isRepetition(thrawn::Position* pos)
{
    if (pos->fifty_move < 4)
        return 0;

    const int oldest_reversible = std::max(0, pos->repetition_index - pos->fifty_move);
    int seen = 0;
    for (int i = pos->repetition_index - 1; i >= oldest_reversible; i -= 2)
    {
        if (pos->repetition_table[i] == pos->zobristKey)
        {
            // Inside the search one repetition is a draw. A position of the
            // game itself has to have come up twice already.
            if (!SwRepStrict || pos->repetition_index - i + 1 < pos->ply || ++seen == 2)
                return 1;
        }
    }
    return 0;
}

#ifdef THRAWN_TUNE
void tune_rebuild_tables() {
    lmr_table = build_lmr_table();
    lmr_fine_table = build_lmr_fine_table();
}
#endif
