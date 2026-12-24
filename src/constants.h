#ifndef CONSTANTS_H
#define CONSTANTS_H

#include <cstdint>
#include <array>
#include <string>
#include <unordered_map>

using namespace std;

// A tuning build (make TUNE=1) turns the constants marked TUNABLE into
// variables that `setoption` can set (src/tune.cpp lists them with their
// ranges), so a tuner can play one set of values against another. In every
// other build they are the compile-time constants below.
#ifdef THRAWN_TUNE
#define TUNABLE inline
#else
#define TUNABLE constexpr
#endif

// The network's output scale is a search constant in all but name: every
// margin below is compared with what it produces. A tuning build can stretch
// it, in percent of the scale the network file carries; the tuned value goes
// back into the network file's header.
TUNABLE int NNUE_TUNE_SCALE_PERCENT = 116;

// ----------------------------------------
// Some constants used in the search
// ----------------------------------------
constexpr int SEARCH_INFINITY = 50000;
#define mateVal 49000
#define mateScore 48000
#define MAX_DEPTH 64

constexpr int KILLER_MOVES   = 2;
constexpr int HISTORY_SIZE   = 12;
constexpr int MAX_THREADS    = 16;

// UCI "Hash" option bounds, in MB. Declared in the `uci` handshake, used to
// clamp `setoption`, and used for the startup allocation, so all three agree.
constexpr int TT_DEFAULT_MB  = 256;
constexpr int TT_MIN_MB      = 1;
constexpr int TT_MAX_MB      = 16384;
constexpr int NODE_COUNTER_BATCH = 1024;

TUNABLE std::array<int, 6> PIECE_VALUES = {100, 320, 345, 500, 850, 20000};

constexpr int SEARCH_ASPIRATION_WINDOW_DEPTH = 4;
TUNABLE int SEARCH_ASPIRATION_WINDOW_SIZE = 11;
constexpr int SEARCH_ASPIRATION_THREAD_DELTA = 2;
constexpr int SEARCH_ASPIRATION_THREAD_CYCLE = 4;
constexpr int SEARCH_CHECK_EXTENSION = 1;

// History bonus/malus are linear in depth and capped well below the table
// limit, so a single deep update cannot saturate an entry.
TUNABLE int SEARCH_HISTORY_MAX = 10000;
TUNABLE int SEARCH_HISTORY_BONUS_DEPTH = 158;
TUNABLE int SEARCH_HISTORY_BONUS_BIAS = 16;
TUNABLE int SEARCH_HISTORY_BONUS_MAX = 1500;
TUNABLE int SEARCH_HISTORY_MALUS_DEPTH = 300;
TUNABLE int SEARCH_HISTORY_MALUS_BIAS = 10;
TUNABLE int SEARCH_HISTORY_MALUS_MAX = 2450;
constexpr int SEARCH_CONTINUATION_HISTORY_NUMERATOR = 3;
constexpr int SEARCH_CONTINUATION_HISTORY_DENOMINATOR = 4;
// Continuation history looks 1 and 2 plies back; the older ply carries less.
constexpr int SEARCH_CONTINUATION_HISTORY_PLIES = 2;
#ifdef THRAWN_TUNE
constexpr int SEARCH_CONTINUATION_HISTORY_KINDS = 2;
#else
constexpr int SEARCH_CONTINUATION_HISTORY_KINDS = 1;
#endif
constexpr int SEARCH_CONTINUATION_HISTORY_DECAY_NUMERATOR = 3;
constexpr int SEARCH_CONTINUATION_HISTORY_DECAY_DENOMINATOR = 4;

// Correction history is keyed on pawn structure, so entries generalize across
// positions that share it. Applied as weight * entry / 512.
constexpr int SEARCH_CORRECTION_HISTORY_SIZE = 16384;
TUNABLE int SEARCH_CORRECTION_HISTORY_MAX = 930;
TUNABLE int SEARCH_CORRECTION_HISTORY_WEIGHT = 24;
constexpr int SEARCH_CORRECTION_HISTORY_DEPTH_DIVISOR = 8;
// Further tables share the pawn table's update rule, each keyed on a different
// slice of the position; their corrections add, weighted the same way.
TUNABLE int SEARCH_NONPAWN_CORRECTION_WEIGHT = 24;
TUNABLE int SEARCH_MINOR_CORRECTION_WEIGHT = 15;
TUNABLE int SEARCH_CONT_CORRECTION_WEIGHT = 16;

constexpr int SEARCH_QUEEN_PROMOTION_SCORE = 10499;

// Quiet ordering, per unit of the moving piece's value: moving a piece out of
// an attack by a cheaper piece, or into one.
TUNABLE int SEARCH_THREAT_ESCAPE_BONUS = 50;
TUNABLE int SEARCH_THREAT_ENTER_PENALTY = 45;

// Reverse futility: margin scales with depth, one depth step cheaper when the
// eval trend is with us. No lower depth bound beyond the floor.
TUNABLE int SEARCH_REVERSE_FUTILITY_MAX_DEPTH = 11;
TUNABLE int SEARCH_REVERSE_FUTILITY_DEPTH_MUL = 80;
TUNABLE int SEARCH_REVERSE_FUTILITY_MIN = 22;

// Razoring: linear in depth and applied at every depth, since the margin
// outruns any real eval gap long before the depth matters.
TUNABLE int SEARCH_RAZOR_DEPTH_FACTOR = 330;

TUNABLE int SEARCH_NULL_MOVE_MIN_DEPTH = 2;
constexpr int SEARCH_NULL_MOVE_BASE_REDUCTION = 4;
constexpr int SEARCH_NULL_MOVE_DEPTH_DIVISOR = 3;
TUNABLE int SEARCH_NULL_MOVE_EVAL_DIVISOR = 130;
TUNABLE int SEARCH_NULL_MOVE_EVAL_BONUS_MAX = 4;
TUNABLE int SEARCH_NULL_MOVE_VERIFICATION_DEPTH = 18;

// Move-loop futility, keyed on the LMR-reduced depth rather than node depth.
TUNABLE int SEARCH_FUTILITY_MAX_DEPTH = 10;
TUNABLE int SEARCH_FUTILITY_BASE_MARGIN = 159;
TUNABLE int SEARCH_FUTILITY_DEPTH_FACTOR = 153;

// Late move pruning: (BASE + depth^2) / (2 - improving) over all moves seen.
// The quadratic bounds its own reach, so no separate depth limit.
TUNABLE int SEARCH_LATE_MOVE_PRUNING_BASE = 3;

TUNABLE int SEARCH_HISTORY_PRUNING_MAX_DEPTH = 6;
TUNABLE int SEARCH_HISTORY_PRUNING_DEPTH_MARGIN = 5900;

// LMR starts at the second move (fourth at the root) from depth 2 up.
constexpr int SEARCH_LMR_FIRST_MOVE = 1;
TUNABLE int SEARCH_LMR_ROOT_EXTRA_MOVES = 1;
TUNABLE int SEARCH_LMR_MIN_DEPTH = 2;
TUNABLE int SEARCH_LMR_CUT_NODE_REDUCTION = 2;
TUNABLE int SEARCH_LMR_QUIET_HISTORY_DIVISOR = 13000;
TUNABLE int SEARCH_LMR_CAPTURE_HISTORY_DIVISOR = 4096;
TUNABLE int SEARCH_LMR_HISTORY_CAP = 6;

TUNABLE int SEARCH_SINGULAR_EXTENSION_MIN_DEPTH = 8;
TUNABLE int SEARCH_SINGULAR_EXTENSION_DEPTH_MARGIN = 4;
constexpr int SEARCH_SINGULAR_BETA_DEPTH_MARGIN = 1;
TUNABLE int SEARCH_SINGULAR_DOUBLE_MARGIN = 13;
TUNABLE int SEARCH_SINGULAR_NEGATIVE_EXTENSION = 2;

TUNABLE int SEARCH_PROBCUT_MIN_DEPTH = 6;
TUNABLE int SEARCH_PROBCUT_REDUCTION = 5;
TUNABLE int SEARCH_PROBCUT_MARGIN = 190;
TUNABLE int SEARCH_PROBCUT_IMPROVING_MARGIN = 40;
constexpr int SEARCH_PROBCUT_SEE_MARGIN = 0;

// Internal iterative reductions: with no TT move to guide ordering at a deep
// node, reduce one ply so the cheaper search can seed the TT with a move.
TUNABLE int SEARCH_IIR_MIN_DEPTH = 4;
constexpr int SEARCH_IIR_REDUCTION = 1;

// From this depth on a node searches enough moves that building its own
// accumulators first saves more than it costs (nnue_prepare_children).
constexpr int SEARCH_PREPARE_CHILDREN_MIN_DEPTH = 2;

TUNABLE int SEARCH_QSEARCH_DELTA_MARGIN = 115;

// Move-loop futility for captures (not checks): eval plus the victim still
// cannot reach alpha.
TUNABLE int SEARCH_CAPTURE_FUTILITY_MAX_DEPTH = 4;
TUNABLE int SEARCH_CAPTURE_FUTILITY_BASE = 280;
TUNABLE int SEARCH_CAPTURE_FUTILITY_DEPTH_FACTOR = 150;

// Static eval shrinks toward a draw as the 50-move counter runs:
// eval * (DIVISOR - fifty_move) / DIVISOR.
TUNABLE int SEARCH_FIFTY_MOVE_DAMPING_DIVISOR = 220;

// Aspiration: after a fail-high, the re-search runs up to this many plies
// shallower than the iteration's depth.
TUNABLE int SEARCH_ASPIRATION_MAX_FAIL_HIGH_REDUCTION = 3;
TUNABLE int SEARCH_QSEARCH_SEE_MARGIN = -26;

TUNABLE int SEARCH_SEE_PRUNE_MAX_DEPTH = 10;
TUNABLE int SEARCH_SEE_PRUNE_CAPTURE_MARGIN = 96;
TUNABLE int SEARCH_SEE_PRUNE_QUIET_MARGIN = 21;

// lmr_table[d][m] = int(SEARCH_LMR_TABLE_BASE + log(d) * log(m) / SEARCH_LMR_TABLE_DIVISOR)
TUNABLE double SEARCH_LMR_TABLE_BASE = 0.99;
TUNABLE double SEARCH_LMR_TABLE_DIVISOR = 3.14;
constexpr int SEARCH_LMR_TABLE_MOVES = 64;

constexpr int SEARCH_TACTICAL_CAPTURE_BASE_SCORE = 10000;
constexpr int SEARCH_TACTICAL_VICTIM_MULTIPLIER = 8;
constexpr int SEARCH_TACTICAL_ATTACKER_DIVISOR = 8;
constexpr int SEARCH_TACTICAL_CAPTURE_HISTORY_DIVISOR = 4;
constexpr int SEARCH_TACTICAL_QUEEN_PROMOTION_BONUS = 800;
constexpr int SEARCH_TACTICAL_UNDERPROMOTION_OFFSET = 1000;
constexpr int SEARCH_BAD_CAPTURE_BASE_SCORE = -5000;
constexpr int SEARCH_BAD_CAPTURE_VICTIM_DIVISOR = 2;
constexpr int SEARCH_BAD_CAPTURE_HISTORY_DIVISOR = 8;
constexpr int SEARCH_BAD_CAPTURE_SEE_FLOOR = -2000;

constexpr int SEARCH_SMP_VOTE_SCORE_OFFSET = 14;

// Finer steps for constants that are small integers above; each default gives
// exactly the integer formula.
TUNABLE int TUNE_NMP_BASE = 400;           // hundredths of a ply
TUNABLE int TUNE_NMP_DEPTH = 100;          // hundredths of a ply per three plies
TUNABLE int TUNE_LMP = 100;                // percent of depth^2
TUNABLE int TUNE_SINGULAR_MARGIN = 16;     // sixteenths per ply
TUNABLE int TUNE_CONT_BONUS = 75;          // percent of the quiet bonus
TUNABLE int TUNE_CONT_DECAY = 70;          // percent per ply further back
TUNABLE int TUNE_FROM_TO = 155;            // percent, against the continuation tables
TUNABLE int TUNE_CORR_RATE = 115;          // percent
TUNABLE int TUNE_VICTIM = 80;              // tenths
TUNABLE int TUNE_CAPTURE_HISTORY = 120;    // percent
TUNABLE int TUNE_ASPIRATION_GROWTH = 1200; // 3000ths
TUNABLE int TUNE_TT_AGE = 8;               // plies one search is worth
TUNABLE int TUNE_TT_KEEP = 4;              // plies deeper an entry must be to outlive a new one
TUNABLE int TUNE_FAIL_LOW = 109;           // percent
TUNABLE int TUNE_FAIL_LOW_MAIN = 50;       // percent of that for the from-to table
TUNABLE int TUNE_LMR_CONT = 750;
TUNABLE int TUNE_IIR_TT_GAP = 5;           // plies
TUNABLE int TUNE_RFP_CORR = 50;            // percent of the correction
TUNABLE int TUNE_CAPTURE_BONUS = 78;      // percent
TUNABLE int TUNE_CAPTURE_MALUS = 100;      // percent
TUNABLE int TUNE_SINGULAR_DEPTH = 47;      // percent
TUNABLE int TUNE_TT_CUT_BONUS = 55;       // percent of the quiet bonus
TUNABLE int TUNE_CHECK_BONUS = 8000;
TUNABLE int TUNE_THREAT_BONUS = 5000;
TUNABLE int TUNE_HIGH_BLEND = 70;         // hundredths of a ply that beta weighs
TUNABLE int TUNE_RFP_BLEND = 50;           // percent of eval, the rest is beta
TUNABLE int TUNE_STAND_PAT_BLEND = 50;     // percent of the stand pat, the rest is beta
TUNABLE int TUNE_CONT_PRUNE = 3600;
TUNABLE int TUNE_VICTIM_CREDIT = 53;       // tenths
TUNABLE int TUNE_ALPHA_RAISE = 2;          // plies
TUNABLE int TUNE_LMP_FALLING = 50;         // percent of the count when not improving
TUNABLE int TUNE_RFP_TREND = 100;          // percent of a depth step
TUNABLE int TUNE_OLDER_PLY = 100;          // percent, the table two plies back in the score
TUNABLE int TUNE_CORR_CLAMP = 275;
TUNABLE int TUNE_FAIL_LOW_COUNT = 12;
TUNABLE int TUNE_FAIL_LOW_EVAL = 66;
TUNABLE int TUNE_FAIL_LOW_PREVIOUS = 32;
TUNABLE int TUNE_FAIL_LOW_DEPTH = 5;
TUNABLE int TUNE_EVAL_HIST = 88;          // percent
TUNABLE int TUNE_EVAL_HIST_OFFSET = 0;
TUNABLE int TUNE_DEEPER_MARGIN = 25;
TUNABLE int TUNE_SHALLOWER_MARGIN = 10;
TUNABLE int TUNE_ALPHA_RAISE_MAX = 16;
TUNABLE int TUNE_ATTACKER = 100;           // percent
TUNABLE int TUNE_PROBCUT_SEE = 100;        // percent
TUNABLE int TUNE_IMPROVING_BETA = -45;
TUNABLE int TUNE_EVAL_HIST_SLOPE = 400;    // hundredths
TUNABLE int TUNE_IMPROVING = 0;
TUNABLE int TUNE_WORSENING = 0;
TUNABLE int TUNE_CHECK_SAFE = -55;
TUNABLE int TUNE_EVAL_ORDER_DEPTH = 6;
TUNABLE int TUNE_LMR_SWING = 120;          // hundredths of a ply per 100 centipawns
TUNABLE int TUNE_ODDS_PRUNE = 2200;        // log-odds in thousandths
TUNABLE int TUNE_ODDS_PRUNE_DEPTH = 800;
TUNABLE int TUNE_ODDS_RFP = 1240;
TUNABLE int TUNE_ODDS_RFP_STRETCH = 65;    // percent
TUNABLE int TUNE_ODDS_RAZOR = 2000;
TUNABLE int TUNE_ODDS_CAP = 0;
TUNABLE int TUNE_ODDS_QS = 3000;
TUNABLE int TUNE_ODDS_LMR = 100;           // hundredths of a ply per unit of log-odds
TUNABLE int TUNE_ODDS_LMR_BASE = -95;      // hundredths of a ply
TUNABLE int TUNE_RAZOR_BASE = 0;
TUNABLE int TUNE_RFP_BASE = 0;
TUNABLE int TUNE_NMP_EVAL = -35;
TUNABLE int TUNE_HIGH_EVAL = 150;
TUNABLE int TUNE_RFP_THREAT = 65;
TUNABLE int TUNE_LMP_TT_PV = 150;          // percent
TUNABLE int TUNE_CUTOFFS = 2;
TUNABLE int TUNE_MALUS_DECAY = 60;         // 64ths per move
TUNABLE int TUNE_OLD_KILLER = 4000;
TUNABLE int TUNE_NMP_MARGIN = 150;
TUNABLE int TUNE_SEE_RECORD = 100;         // percent
TUNABLE int TUNE_SINGULAR_BONUS = 100;     // percent
TUNABLE int TUNE_SURPRISE_MARGIN = 25;
TUNABLE int TUNE_TT_MOVE_MALUS = 50;       // percent
TUNABLE int TUNE_QS_CAPTURE = 100;         // percent
TUNABLE int TUNE_CORR_CONT4 = 16;
TUNABLE int TUNE_SINGULAR_CREDIT = 100;    // percent
TUNABLE int TUNE_HISTORY_AGE = 75;         // percent
TUNABLE int TUNE_LMR_HISTORY_OFFSET = -3000;

// ----------------------------------------
// Time management
// ----------------------------------------
// `soft` gates whether another iterative deepening iteration is started; `hard`
// aborts the search wherever it is. See notes/time-management-2026-09.md.

// UCI "Move Overhead" option bounds, in ms. 50 is what keeps a reserve behind
// each move once the clock settles into its low-time equilibrium.
constexpr int TM_MOVE_OVERHEAD_DEFAULT = 50;
constexpr int TM_MOVE_OVERHEAD_MIN     = 0;
constexpr int TM_MOVE_OVERHEAD_MAX     = 5000;

constexpr int TM_SAFETY_MS      = 10;
constexpr int TM_SINGLE_MOVE_MS = 250;

// Sudden death / Fischer. The horizon assumes the game runs this many more
// moves, so their increment counts as time we can already spend against.
constexpr int    TM_FISCHER_HORIZON = 50;
constexpr double TM_SD_SOFT_CAP     = 0.4193;
constexpr double TM_SD_SOFT_SCALE   = 0.0575;
constexpr double TM_SD_HARD_CAP     = 0.9221;
constexpr double TM_SD_HARD_MULT    = 5.928;

// Cyclic. The horizon divisor front-loads the allocation, since every later
// move re-derives its own share from what is left.
constexpr double TM_CYC_SOFT_CAP    = 0.9;
constexpr double TM_CYC_SOFT_SCALE  = 0.9;
constexpr double TM_CYC_HORIZON_DIV = 2.5;
constexpr double TM_CYC_HARD_CAP    = 0.8;
constexpr double TM_CYC_HARD_MULT   = 5.5;

constexpr int TM_MIN_DEPTH         = 5;
constexpr int TM_SCORE_TREND_PLIES = 3;

// Soft-bound scaler (a): best-move stability.
constexpr double TM_STABILITY_BASE = 1.3110;
constexpr double TM_STABILITY_STEP = 0.0533;
constexpr int    TM_STABILITY_MAX  = 10;

// (b) Score trend. Coefficients 0.0262 / 0.0261 divided by 1.85, Thrawn's cp
// inflation versus the WDL-normalised scale -
// see the eval-scale calibration in notes/search-rewrite-2026-08.md.
constexpr double TM_SCORE_BASE        = 0.1127;
constexpr double TM_SCORE_RECENT_COEF = 0.0142;
constexpr double TM_SCORE_PREV_COEF   = 0.0141;
constexpr double TM_SCORE_MIN         = 0.5028;
constexpr double TM_SCORE_MAX         = 1.6561;

// (c) Node effort: the share of the tree spent on the best root move.
constexpr double TM_NODE_BASE     = 0.4499;
constexpr double TM_NODE_COEF     = 2.2669;
constexpr double TM_NODE_MIN      = 0.5630;
constexpr double TM_NODE_DECISIVE = 0.5;

constexpr int TM_MATE_STABILITY = 3;

enum{
    white,
    black,
    both
};

// encode pieces
// white ->-> black
enum {P, N, B, R, Q, K, p, n, b, r, q, k};

enum {rook, bishop};

enum {all_moves, only_captures, only_quiets};

enum {wks=1, wqs=2, bks=4, bqs=8};

enum {
    a8, b8, c8, d8, e8, f8, g8, h8,
    a7, b7, c7, d7, e7, f7, g7, h7,
    a6, b6, c6, d6, e6, f6, g6, h6,
    a5, b5, c5, d5, e5, f5, g5, h5,
    a4, b4, c4, d4, e4, f4, g4, h4,
    a3, b3, c3, d3, e3, f3, g3, h3,
    a2, b2, c2, d2, e2, f2, g2, h2,
    a1, b1, c1, d1, e1, f1, g1, h1, null_sq
};


constexpr int BOARD_SIZE = 64;


// CONSTANTS (only declarations)

// ASCII pieces
extern const array<char, 12>ascii_pieces;

extern const unordered_map<char, int> char_pieces;

extern const unordered_map<int, char> promoted_pieces;



extern const uint64_t not_a_file;
extern const uint64_t not_h_file;
extern const uint64_t not_hg_file;
extern const uint64_t not_ab_file;
extern const std::array<const char*, 64> square_to_coordinates;

extern const std::array<int, 64> bishop_relevant_bits;
extern const std::array<int, 64> rook_relevant_bits;

extern const std::array<int, 64> update_castling_right_values;

extern std::array<uint64_t, 64> rook_magic_nums;
extern std::array<uint64_t, 64> bishop_magic_nums;

// FEN position test cases
extern const char* start_position;
extern const char* position_2;
extern const char* position_3;
extern const char* position_4;
extern const char* position_5;
extern const char* position_6;

#endif
