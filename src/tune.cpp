#include "tune.h"

#ifdef THRAWN_TUNE

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <iostream>

#include "constants.h"
#include "switches.h"

namespace {

// A tunable is an int, or a real shown to the tuner in hundredths.
struct Tunable {
    const char* name;
    int* value;
    double* real;
    int min;
    int max;
    int step;  // how far "SwUp<name>" moves it, 0 for none

    int get() const {
        return value ? *value : static_cast<int>(std::lround(*real * 100.0));
    }
    void set(int v) const {
        if (value)
            *value = v;
        else
            *real = v / 100.0;
    }
};

const Tunable tunables[] = {
    {"EvalScalePercent", &NNUE_TUNE_SCALE_PERCENT, nullptr, 50, 200, 11},
    {"AspirationWindow", &SEARCH_ASPIRATION_WINDOW_SIZE, nullptr, 4, 40, 3},
    {"RfpDepthMul", &SEARCH_REVERSE_FUTILITY_DEPTH_MUL, nullptr, 40, 160, 24},
    {"RfpMin", &SEARCH_REVERSE_FUTILITY_MIN, nullptr, 0, 80, 19},
    {"RazorDepthFactor", &SEARCH_RAZOR_DEPTH_FACTOR, nullptr, 150, 700, 128},
    {"NmpEvalDivisor", &SEARCH_NULL_MOVE_EVAL_DIVISOR, nullptr, 50, 300, 48},
    {"FutilityBase", &SEARCH_FUTILITY_BASE_MARGIN, nullptr, 60, 320, 64},
    {"FutilityDepthFactor", &SEARCH_FUTILITY_DEPTH_FACTOR, nullptr, 60, 320, 56},
    {"SingularDoubleMargin", &SEARCH_SINGULAR_DOUBLE_MARGIN, nullptr, 0, 50, 6},
    {"ProbcutMargin", &SEARCH_PROBCUT_MARGIN, nullptr, 80, 400, 72},
    {"ProbcutImprovingMargin", &SEARCH_PROBCUT_IMPROVING_MARGIN, nullptr, 0, 120, 40},
    {"QsDeltaMargin", &SEARCH_QSEARCH_DELTA_MARGIN, nullptr, 60, 320, 60},
    {"CaptureFutilityBase", &SEARCH_CAPTURE_FUTILITY_BASE, nullptr, 100, 460, 96},
    {"CaptureFutilityDepthFactor", &SEARCH_CAPTURE_FUTILITY_DEPTH_FACTOR, nullptr, 60, 300, 64},
    {"SeeCaptureMargin", &SEARCH_SEE_PRUNE_CAPTURE_MARGIN, nullptr, 40, 200, 40},
    {"SeeQuietMargin", &SEARCH_SEE_PRUNE_QUIET_MARGIN, nullptr, 5, 80, 10},
    {"QsSeeMargin", &SEARCH_QSEARCH_SEE_MARGIN, nullptr, -120, 40, 48},
    {"HistoryBonusDepth", &SEARCH_HISTORY_BONUS_DEPTH, nullptr, 80, 400, 72},
    {"HistoryBonusBias", &SEARCH_HISTORY_BONUS_BIAS, nullptr, -100, 200, 96},
    {"HistoryBonusMax", &SEARCH_HISTORY_BONUS_MAX, nullptr, 600, 3000, 560},
    {"HistoryMalusDepth", &SEARCH_HISTORY_MALUS_DEPTH, nullptr, 100, 520, 104},
    {"HistoryMalusBias", &SEARCH_HISTORY_MALUS_BIAS, nullptr, -200, 150, 112},
    {"HistoryMalusMax", &SEARCH_HISTORY_MALUS_MAX, nullptr, 800, 3800, 720},
    {"HistoryPruningMargin", &SEARCH_HISTORY_PRUNING_DEPTH_MARGIN, nullptr, 2500, 12000, 2240},
    {"LmrQuietHistoryDivisor", &SEARCH_LMR_QUIET_HISTORY_DIVISOR, nullptr, 5000, 22000, 3520},
    {"LmrCaptureHistoryDivisor", &SEARCH_LMR_CAPTURE_HISTORY_DIVISOR, nullptr, 2000, 8200, 1440},
    {"CorrPawnWeight", &SEARCH_CORRECTION_HISTORY_WEIGHT, nullptr, 8, 60, 11},
    {"CorrNonpawnWeight", &SEARCH_NONPAWN_CORRECTION_WEIGHT, nullptr, 8, 60, 11},
    {"CorrMinorWeight", &SEARCH_MINOR_CORRECTION_WEIGHT, nullptr, 6, 50, 10},
    {"CorrContWeight", &SEARCH_CONT_CORRECTION_WEIGHT, nullptr, 4, 40, 10},
    {"FiftyMoveDivisor", &SEARCH_FIFTY_MOVE_DAMPING_DIVISOR, nullptr, 150, 400, 64},
    {"LmrBase100", nullptr, &SEARCH_LMR_TABLE_BASE, 40, 160, 20},
    {"LmrDivisor100", nullptr, &SEARCH_LMR_TABLE_DIVISOR, 200, 450, 42},
    {"ThreatEscape", &SEARCH_THREAT_ESCAPE_BONUS, nullptr, 0, 150, 32},
    {"ThreatEnter", &SEARCH_THREAT_ENTER_PENALTY, nullptr, 0, 150, 32},
    {"RfpMaxDepth", &SEARCH_REVERSE_FUTILITY_MAX_DEPTH, nullptr, 4, 20, 3},
    {"NmpEvalMax", &SEARCH_NULL_MOVE_EVAL_BONUS_MAX, nullptr, 1, 8, 1},
    {"HistPruneMaxDepth", &SEARCH_HISTORY_PRUNING_MAX_DEPTH, nullptr, 2, 14, 1},
    {"SingularTtDepth", &SEARCH_SINGULAR_EXTENSION_DEPTH_MARGIN, nullptr, 1, 6, 1},
    {"ProbcutMinDepth", &SEARCH_PROBCUT_MIN_DEPTH, nullptr, 3, 9, 1},
    {"ProbcutReduction", &SEARCH_PROBCUT_REDUCTION, nullptr, 1, 6, 1},
    {"IirMinDepth", &SEARCH_IIR_MIN_DEPTH, nullptr, 2, 9, 1},
    {"CapFutMaxDepth", &SEARCH_CAPTURE_FUTILITY_MAX_DEPTH, nullptr, 2, 14, 2},
    {"SeeMaxDepth", &SEARCH_SEE_PRUNE_MAX_DEPTH, nullptr, 4, 20, 3},
    {"FutMaxDepth", &SEARCH_FUTILITY_MAX_DEPTH, nullptr, 4, 20, 3},
    {"AspMaxHighReduction", &SEARCH_ASPIRATION_MAX_FAIL_HIGH_REDUCTION, nullptr, 0, 6, 1},
    {"NmpBase", &TUNE_NMP_BASE, nullptr, 200, 700, 64},
    {"NmpDepth", &TUNE_NMP_DEPTH, nullptr, 50, 180, 12},
    {"Lmp", &TUNE_LMP, nullptr, 40, 250, 32},
    {"SingularMargin", &TUNE_SINGULAR_MARGIN, nullptr, 2, 48, 6},
    {"ContBonus", &TUNE_CONT_BONUS, nullptr, 20, 200, 32},
    {"ContDecay", &TUNE_CONT_DECAY, nullptr, 20, 150, 32},
    {"FromTo", &TUNE_FROM_TO, nullptr, 50, 400, 80},
    {"CorrRate", &TUNE_CORR_RATE, nullptr, 30, 300, 48},
    {"Victim", &TUNE_VICTIM, nullptr, 20, 200, 40},
    {"CaptureHistory", &TUNE_CAPTURE_HISTORY, nullptr, 20, 300, 56},
    {"AspGrowth", &TUNE_ASPIRATION_GROWTH, nullptr, 300, 3000, 350},
    {"TtAge", &TUNE_TT_AGE, nullptr, 1, 20, 3},
    {"TtKeep", &TUNE_TT_KEEP, nullptr, 0, 8, 1},
    {"FailLow", &TUNE_FAIL_LOW, nullptr, 0, 400, 48},
    {"FailLowMain", &TUNE_FAIL_LOW_MAIN, nullptr, 0, 200, 32},
    {"LmrCont", &TUNE_LMR_CONT, nullptr, 0, 3000, 400},
    {"IirTtGap", &TUNE_IIR_TT_GAP, nullptr, 1, 12, 1},
    {"RfpCorrection", &TUNE_RFP_CORR, nullptr, 0, 200, 40},
    {"CaptureBonus", &TUNE_CAPTURE_BONUS, nullptr, 20, 300, 40},
    {"CaptureMalus", &TUNE_CAPTURE_MALUS, nullptr, 20, 300, 40},
    {"LmrHistoryCap", &SEARCH_LMR_HISTORY_CAP, nullptr, 1, 10, 1},
    {"SingularNegative", &SEARCH_SINGULAR_NEGATIVE_EXTENSION, nullptr, 0, 5, 1},
    {"SingularMinDepth", &SEARCH_SINGULAR_EXTENSION_MIN_DEPTH, nullptr, 3, 12, 1},
    {"SingularDepth", &TUNE_SINGULAR_DEPTH, nullptr, 25, 80, 6},
    {"LmpBase", &SEARCH_LATE_MOVE_PRUNING_BASE, nullptr, 1, 10, 1},
    {"NmpMinDepth", &SEARCH_NULL_MOVE_MIN_DEPTH, nullptr, 1, 8, 1},
    {"TtCutBonus", &TUNE_TT_CUT_BONUS, nullptr, 0, 400, 48},
    {"CheckBonusSize", &TUNE_CHECK_BONUS, nullptr, 0, 40000, 4000},
    {"ThreatBonusSize", &TUNE_THREAT_BONUS, nullptr, 0, 40000, 2880},
    {"HighBlend", &TUNE_HIGH_BLEND, nullptr, 0, 1000, 64},
    {"RfpBlend", &TUNE_RFP_BLEND, nullptr, 0, 100, 27},
    {"StandPatBlend", &TUNE_STAND_PAT_BLEND, nullptr, 0, 100, 27},
    {"ContPrune", &TUNE_CONT_PRUNE, nullptr, 500, 15000, 1280},
    {"VictimCredit", &TUNE_VICTIM_CREDIT, nullptr, 0, 300, 32},
    {"AlphaRaiseDepth", &TUNE_ALPHA_RAISE, nullptr, 0, 5, 1},
    {"LmpFalling", &TUNE_LMP_FALLING, nullptr, 20, 100, 16},
    {"RfpTrend", &TUNE_RFP_TREND, nullptr, 0, 250, 40},
    {"OlderPly", &TUNE_OLDER_PLY, nullptr, 0, 250, 40},
    {"CorrClamp", &TUNE_CORR_CLAMP, nullptr, 64, 1024, 102},
    {"FailLowCount", &TUNE_FAIL_LOW_COUNT, nullptr, 1, 30, 3},
    {"FailLowEval", &TUNE_FAIL_LOW_EVAL, nullptr, 0, 300, 32},
    {"FailLowPrevious", &TUNE_FAIL_LOW_PREVIOUS, nullptr, 0, 300, 32},
    {"FailLowDepth", &TUNE_FAIL_LOW_DEPTH, nullptr, 1, 12, 1},
    {"HistoryMax", &SEARCH_HISTORY_MAX, nullptr, 6000, 30000, 4500},
    {"LmrRootExtra", &SEARCH_LMR_ROOT_EXTRA_MOVES, nullptr, 0, 6, 1},
    {"EvalHistSize", &TUNE_EVAL_HIST, nullptr, 0, 400, 56},
    {"EvalHistOffset", &TUNE_EVAL_HIST_OFFSET, nullptr, -400, 400, 128},
    {"DeeperMargin", &TUNE_DEEPER_MARGIN, nullptr, 0, 150, 19},
    {"ShallowerMargin", &TUNE_SHALLOWER_MARGIN, nullptr, 0, 60, 6},
    {"AlphaRaiseMax", &TUNE_ALPHA_RAISE_MAX, nullptr, 4, 30, 3},
    {"CorrMax", &SEARCH_CORRECTION_HISTORY_MAX, nullptr, 256, 4096, 410},
    {"NmpVerifyDepth", &SEARCH_NULL_MOVE_VERIFICATION_DEPTH, nullptr, 4, 40, 6},
    {"LmrMinDepth", &SEARCH_LMR_MIN_DEPTH, nullptr, 2, 6, 1},
    {"CutNodeReduction", &SEARCH_LMR_CUT_NODE_REDUCTION, nullptr, 0, 5, 1},
    {"AttackerWeight", &TUNE_ATTACKER, nullptr, 0, 400, 80},
    {"ProbcutSee", &TUNE_PROBCUT_SEE, nullptr, 0, 200, 48},
    {"ImprovingBetaMargin", &TUNE_IMPROVING_BETA, nullptr, -200, 200, 64},
    {"EvalHistSlope", &TUNE_EVAL_HIST_SLOPE, nullptr, 50, 2000, 192},
    {"ImprovingOffset", &TUNE_IMPROVING, nullptr, -100, 100, 19},
    {"WorseningOffset", &TUNE_WORSENING, nullptr, -100, 100, 19},
    {"CheckSafe", &TUNE_CHECK_SAFE, nullptr, -400, 100, 64},
    {"EvalOrderDepth", &TUNE_EVAL_ORDER_DEPTH, nullptr, 1, 30, 2},
    {"LmrSwingScale", &TUNE_LMR_SWING, nullptr, 0, 800, 80},
    {"OddsPruneBase", &TUNE_ODDS_PRUNE, nullptr, -20000, 20000, 640},
    {"OddsRfpBase", &TUNE_ODDS_RFP, nullptr, -20000, 20000, 400},
    {"OddsRfpStretch", &TUNE_ODDS_RFP_STRETCH, nullptr, 0, 300, 32},
    {"OddsRazorBase", &TUNE_ODDS_RAZOR, nullptr, -20000, 20000, 640},
    {"OddsCapture", &TUNE_ODDS_CAP, nullptr, -10000, 10000, 640},
    {"OddsQsBase", &TUNE_ODDS_QS, nullptr, -20000, 20000, 640},
    {"OddsPruneDepth", &TUNE_ODDS_PRUNE_DEPTH, nullptr, 0, 5000, 400},
    {"OddsLmrScale", &TUNE_ODDS_LMR, nullptr, 0, 1000, 56},
    {"OddsLmrBase", &TUNE_ODDS_LMR_BASE, nullptr, -1000, 1000, 48},
    {"RazorBase", &TUNE_RAZOR_BASE, nullptr, -300, 400, 128},
    {"RfpBase", &TUNE_RFP_BASE, nullptr, -100, 100, 32},
    {"NmpEvalBase", &TUNE_NMP_EVAL, nullptr, -100, 200, 40},
    {"LmrHistoryOffset", &TUNE_LMR_HISTORY_OFFSET, nullptr, -12000, 12000, 3200},
    {"HighEvalMargin", &TUNE_HIGH_EVAL, nullptr, -100, 600, 75},
    {"RfpThreatMargin", &TUNE_RFP_THREAT, nullptr, 0, 300, 35},
    {"LmpTtPvPercent", &TUNE_LMP_TT_PV, nullptr, 50, 400, 35},
    {"LmrCutoffCount", &TUNE_CUTOFFS, nullptr, 0, 8, 1},
    {"MalusDecayRate", &TUNE_MALUS_DECAY, nullptr, 32, 64, 3},
    {"OldKillerBonus", &TUNE_OLD_KILLER, nullptr, 0, 20000, 2500},
    {"NmpStaticMargin", &TUNE_NMP_MARGIN, nullptr, 0, 400, 50},
    {"SeeRecord", &TUNE_SEE_RECORD, nullptr, 0, 400, 50},
    {"SingularBonusSize", &TUNE_SINGULAR_BONUS, nullptr, 0, 400, 50},
    {"SurpriseMargin", &TUNE_SURPRISE_MARGIN, nullptr, -200, 200, 30},
    {"TtMoveMalusSize", &TUNE_TT_MOVE_MALUS, nullptr, 0, 200, 25},
    {"QsCaptureBonus", &TUNE_QS_CAPTURE, nullptr, 0, 400, 50},
    {"CorrCont4Weight", &TUNE_CORR_CONT4, nullptr, 0, 48, 8},
    {"SingularCredit", &TUNE_SINGULAR_CREDIT, nullptr, 0, 300, 40},
    {"HistoryAge", &TUNE_HISTORY_AGE, nullptr, 10, 100, 15},
    {"ValueKnight", &PIECE_VALUES[1], nullptr, 200, 500, 32},
    {"ValueBishop", &PIECE_VALUES[2], nullptr, 200, 500, 32},
    {"ValueRook", &PIECE_VALUES[3], nullptr, 350, 800, 48},
    {"ValueQueen", &PIECE_VALUES[4], nullptr, 600, 1500, 96},
#define SWITCH_ROW(name) {"Sw" #name, &Sw##name, nullptr, 0, 3, 0},
    SEARCH_SWITCHES(SWITCH_ROW)
#undef SWITCH_ROW
};

constexpr std::size_t tunableCount = sizeof(tunables) / sizeof(tunables[0]);

// SwAll, SwMore and the SwSet... each turn a set of rules on, whatever their own settings.
struct Member { const char* name; int* value; const int* bulk; const int* set; int own = 0; };
Member members[] = {
    {"SwLmpHistory", &SwLmpHistory, &SwAll, &SwSetPrune},
    {"SwLmrCutoffs", &SwLmrCutoffs, &SwAll, &SwSetLmr},
    {"SwLmrOppWorse", &SwLmrOppWorse, &SwAll, &SwSetLmr},
    {"SwBadCapFut", &SwBadCapFut, &SwAll, &SwSetPrune},
    {"SwTtCutHist", &SwTtCutHist, &SwAll, &SwSetCredit},
    {"SwLmrFirstQuiet", &SwLmrFirstQuiet, &SwAll, &SwSetLmr},
    {"SwNoLmrPv", &SwNoLmrPv, &SwAll, &SwSetLmr},
    {"SwSingularBonus", &SwSingularBonus, &SwAll, &SwSetCredit},
    {"SwLmrUndo", &SwLmrUndo, &SwAll, &SwSetLmr},
    {"SwPruneInCheck", &SwPruneInCheck, &SwAll, &SwSetPrune},
    {"SwBonusFirst", &SwBonusFirst, &SwAll, &SwSetCredit},
    {"SwQsFutTt", &SwQsFutTt, &SwAll, &SwSetQs},
    {"SwCheckBonus", &SwCheckBonus, &SwAll, &SwSetOrder},
    {"SwLmrZeroAll", &SwLmrZeroAll, &SwAll, &SwSetLmr},
    {"SwHistAge", &SwHistAge, &SwAll, &SwSetCredit},
    {"SwQsMoveCount", &SwQsMoveCount, &SwAll, &SwSetQs},
    {"SwIirAll", &SwIirAll, &SwAll, &SwSetDepth},
    {"SwTrendTt", &SwTrendTt, &SwAll, &SwSetDepth},
    {"SwSingularQuiet", &SwSingularQuiet, &SwAll, &SwSetDepth},
    {"SwNoCutTtPv", &SwNoCutTtPv, &SwAll, &SwSetLmr},
    {"SwSingularTtHist", &SwSingularTtHist, &SwAll, &SwSetDepth},
    {"SwHindsightUp", &SwHindsightUp, &SwAll, &SwSetDepth},
    {"SwOldKiller", &SwOldKiller, &SwAll, &SwSetOrder},
    {"SwLowPly", &SwLowPly, &SwAll, &SwSetOrder},
    {"SwFutKeep", &SwFutKeep, &SwAll, &SwSetPrune},
    {"SwLmrCorr", &SwLmrCorr, &SwAll, &SwSetLmr},
    {"SwNmpMalus", &SwNmpMalus, &SwAll, &SwSetCredit},
    {"SwHighFailBonus", &SwHighFailBonus, &SwAll, &SwSetCredit},
    {"SwKillerSafe", &SwKillerSafe, &SwAll, &SwSetPrune},
    {"SwBonusCount", &SwBonusCount, &SwAll, &SwSetCredit},
    {"SwLmrCutMore", &SwLmrCutMore, &SwMore, &SwMore},
    {"SwQsDeep", &SwQsDeep, &SwMore, &SwMore},
    {"SwFiftyKey", &SwFiftyKey, &SwMore, &SwMore},
    {"SwIirUpper", &SwIirUpper, &SwMore, &SwMore},
    {"SwIirDeep", &SwIirDeep, &SwMore, &SwMore},
    {"SwQsCheckSee", &SwQsCheckSee, &SwMore, &SwMore},
    {"SwRazorVerify", &SwRazorVerify, &SwMore, &SwMore},
    {"SwQsChecks", &SwQsChecks, &SwMore, &SwMore},
    {"SwRfpCalm", &SwRfpCalm, &SwMore, &SwMore},
    {"SwTriple", &SwTriple, &SwMore, &SwMore},
    {"SwAspAvg", &SwAspAvg, &SwMore, &SwMore},
    {"SwSingularCutOne", &SwSingularCutOne, &SwMore, &SwMore},
};
// Each of these switches puts its numbers at the values fitted for them.
struct Fitted { const int* on; const char* name; int value; };
const Fitted fitted[] = {
    {&SwNumHistMax, "HistoryMax", 11000},
    {&SwNumHistSize, "HistoryMalusDepth", 335},
    {&SwNumHistSize, "HistoryMalusMax", 2400},
    {&SwNumHistSize, "HistoryBonusDepth", 157},
    {&SwNumHistSize, "HistoryMalusBias", 40},
    {&SwNumHistLmr, "LmrHistoryOffset", -3200},
    {&SwNumHistLmr, "LmrQuietHistoryDivisor", 13200},
    {&SwNumHistLmr, "LmrHistoryCap", 6},
    {&SwNumHistOrder, "FromTo", 170},
    {&SwNumHistOrder, "CaptureBonus", 80},
    {&SwNumHistOrder, "CaptureHistory", 130},
    {&SwNumScale, "EvalScalePercent", 118},
    {&SwNumNull, "NmpMinDepth", 2},
    {&SwNumNull, "NmpEvalBase", -36},
    {&SwNumNull, "NmpEvalDivisor", 135},
    {&SwNumNull, "NmpVerifyDepth", 19},
    {&SwNumRfp, "RfpDepthMul", 77},
    {&SwNumRfp, "RfpTrend", 125},
    {&SwNumRfp, "RfpBase", -15},
    {&SwNumRfp, "RazorDepthFactor", 330},
    {&SwNumRfp, "ImprovingBetaMargin", -26},
    {&SwNumCapt, "CapFutMaxDepth", 4},
    {&SwNumCapt, "CaptureFutilityBase", 290},
    {&SwNumCapt, "QsDeltaMargin", 105},
    {&SwNumLmp, "Lmp", 80},
    {&SwNumTtKeep, "TtKeep", 4},
    {&SwNumProbcut, "ProbcutReduction", 5},
    {&SwNumProbcut, "ProbcutMinDepth", 6},
    {&SwNumSingular, "SingularMinDepth", 8},
    {&SwNumSingular, "SingularTtDepth", 4},
    {&SwNumSingular, "SingularNegative", 3},
    {&SwNumSingular, "SingularDoubleMargin", 9},
    {&SwNumSingular, "SingularDepth", 45},
    {&SwNumIir, "IirTtGap", 5},
    {&SwNumIir, "LmrRootExtra", 1},
    {&SwNumFailLow, "FailLow", 115},
    {&SwNumFailLow, "FailLowEval", 69},
    {&SwNumFailLow, "FailLowCount", 11},
    {&SwNumFailLow, "FailLowPrevious", 30},
    {&SwNumCorr, "CorrMinorWeight", 13},
    {&SwNumCorr, "CorrRate", 140},
    {&SwNumCorr, "CorrClamp", 300},
    {&SwNumBonus, "TtCutBonus", 35},
    {&SwNumBonus, "CheckSafe", -25},
    {&SwNumBonus, "ThreatEscape", 60},
    {&SwNumMisc, "ShallowerMargin", 9},
    {&SwNumMisc, "AlphaRaiseMax", 15},
    {&SwNumMisc, "AspGrowth", 1300},
    {&SwNumMisc, "AspirationWindow", 10},
    {&SwNumMisc, "SeeQuietMargin", 25},
    {&SwNumMisc, "FiftyMoveDivisor", 245},
    {&SwNumMisc, "ValueQueen", 845},
    {&SwNumMisc, "ValueBishop", 340},
    {&SwNumMore, "HighEvalMargin", 250},
    {&SwNumMore, "SeeRecord", 55},
    {&SwNumMore, "LmrMinDepth", 3},
    {&SwNumMore, "LmrDivisor100", 288},
    {&SwNumMore, "TtMoveMalusSize", 68},
    // each of them on its own, then a step beyond three of them
    {&SwAtHistoryMalusDepth, "HistoryMalusDepth", 335},
    {&SwAtHistoryMalusMax, "HistoryMalusMax", 2400},
    {&SwAtHistoryBonusDepth, "HistoryBonusDepth", 157},
    {&SwAtHistoryMalusBias, "HistoryMalusBias", 40},
    {&SwAtLmrHistoryOffset, "LmrHistoryOffset", -3200},
    {&SwAtLmrQuietHistoryDivisor, "LmrQuietHistoryDivisor", 13200},
    {&SwAtLmrHistoryCap, "LmrHistoryCap", 6},
    {&SwAtFromTo, "FromTo", 170},
    {&SwAtCaptureBonus, "CaptureBonus", 80},
    {&SwAtCaptureHistory, "CaptureHistory", 130},
    {&SwAtNmpMinDepth, "NmpMinDepth", 2},
    {&SwAtNmpEvalBase, "NmpEvalBase", -36},
    {&SwAtNmpEvalDivisor, "NmpEvalDivisor", 135},
    {&SwAtNmpVerifyDepth, "NmpVerifyDepth", 19},
    {&SwAtRfpDepthMul, "RfpDepthMul", 77},
    {&SwAtRfpTrend, "RfpTrend", 125},
    {&SwAtRfpBase, "RfpBase", -15},
    {&SwAtRazorDepthFactor, "RazorDepthFactor", 330},
    {&SwAtImprovingBetaMargin, "ImprovingBetaMargin", -26},
    {&SwAtCapFutMaxDepth, "CapFutMaxDepth", 4},
    {&SwAtCaptureFutilityBase, "CaptureFutilityBase", 290},
    {&SwAtQsDeltaMargin, "QsDeltaMargin", 105},
    {&SwAtProbcutReduction, "ProbcutReduction", 5},
    {&SwAtProbcutMinDepth, "ProbcutMinDepth", 6},
    {&SwAtSingularMinDepth, "SingularMinDepth", 8},
    {&SwAtSingularTtDepth, "SingularTtDepth", 4},
    {&SwAtSingularNegative, "SingularNegative", 3},
    {&SwAtSingularDoubleMargin, "SingularDoubleMargin", 9},
    {&SwAtSingularDepth, "SingularDepth", 45},
    {&SwAtIirTtGap, "IirTtGap", 5},
    {&SwAtLmrRootExtra, "LmrRootExtra", 1},
    {&SwAtFailLow, "FailLow", 115},
    {&SwAtFailLowEval, "FailLowEval", 69},
    {&SwAtFailLowCount, "FailLowCount", 11},
    {&SwAtFailLowPrevious, "FailLowPrevious", 30},
    {&SwAtCorrMinorWeight, "CorrMinorWeight", 13},
    {&SwAtCorrRate, "CorrRate", 140},
    {&SwAtCorrClamp, "CorrClamp", 300},
    {&SwAtTtCutBonus, "TtCutBonus", 35},
    {&SwAtCheckSafe, "CheckSafe", -25},
    {&SwAtThreatEscape, "ThreatEscape", 60},
    {&SwAtShallowerMargin, "ShallowerMargin", 9},
    {&SwAtAlphaRaiseMax, "AlphaRaiseMax", 15},
    {&SwAtAspGrowth, "AspGrowth", 1300},
    {&SwAtAspirationWindow, "AspirationWindow", 10},
    {&SwAtSeeQuietMargin, "SeeQuietMargin", 25},
    {&SwAtFiftyMoveDivisor, "FiftyMoveDivisor", 245},
    {&SwAtValueQueen, "ValueQueen", 845},
    {&SwAtValueBishop, "ValueBishop", 340},
    {&SwAtHighEvalMargin, "HighEvalMargin", 250},
    {&SwAtSeeRecord, "SeeRecord", 55},
    {&SwAtLmrMinDepth, "LmrMinDepth", 3},
    {&SwAtLmrDivisor100, "LmrDivisor100", 288},
    {&SwAtTtMoveMalusSize, "TtMoveMalusSize", 68},
    {&SwFartherScale, "EvalScalePercent", 130},
    {&SwFartherSingular, "SingularMinDepth", 10},
    {&SwFartherTtKeep, "TtKeep", 6},
};

// While SwVary is on, every number with a step stands above its set value if
// its SwUp switch is on and below it if not. A side playing with a random half
// of the switches against a side playing with the other half then compares
// every number raised with the same number lowered.
struct Settings {
    int value[tunableCount];
    bool up[tunableCount] = {};

    Settings() {
        for (std::size_t i = 0; i < tunableCount; ++i)
            value[i] = tunables[i].get();
    }
    void apply() const {
        for (std::size_t i = 0; i < tunableCount; ++i) {
            const Tunable& t = tunables[i];
            if (!t.step)
                continue;
            int at = value[i];
            for (const Fitted& f : fitted)
                if (*f.on && std::string(t.name) == f.name)
                    at = f.value;
            t.set(std::clamp(at + (SwVary ? (up[i] ? t.step : -t.step) : 0), t.min, t.max));
        }
        for (const Member& m : members)
            *m.value = m.own || *m.bulk || *m.set;
        tune_rebuild_tables();
    }
};

Settings& settings() {
    static Settings s;
    return s;
}

bool same_name(const std::string& a, const char* b) {
    std::size_t i = 0;
    for (; i < a.size() && b[i]; ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i])))
            return false;
    }
    return i == a.size() && !b[i];
}

}  // namespace

void tune_print_options() {
    settings();
    for (const Tunable& t : tunables) {
        std::cout << "option name " << t.name << " type spin default " << t.get()
                  << " min " << t.min << " max " << t.max << "\n";
    }
    for (const Tunable& t : tunables)
        if (t.step)
            std::cout << "option name SwUp" << t.name << " type spin default 0 min 0 max 1\n";
}

bool tune_set_option(const std::string& name, const std::string& value) {
    Settings& set = settings();
    const std::string raise = "swup";
    const bool up = name.size() > raise.size() && same_name(name.substr(0, raise.size()), raise.c_str());
    for (std::size_t i = 0; i < tunableCount; ++i) {
        const Tunable& t = tunables[i];
        if (!same_name(up ? name.substr(raise.size()) : name, t.name))
            continue;
        if (!value.empty()) {
            const int v = std::atoi(value.c_str());
            if (up)
                set.up[i] = v != 0;
            else if (t.step)
                set.value[i] = std::clamp(v, t.min, t.max);
            else
                t.set(std::clamp(v, t.min, t.max));
            for (Member& m : members)
                if (!up && same_name(name, m.name))
                    m.own = v != 0;
        }
        set.apply();
        return true;
    }
    return false;
}

#endif
