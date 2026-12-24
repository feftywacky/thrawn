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
    {"EvalScalePercent", &NNUE_TUNE_SCALE_PERCENT, nullptr, 50, 200, 8},
    {"AspirationWindow", &SEARCH_ASPIRATION_WINDOW_SIZE, nullptr, 4, 40, 3},
    {"RfpDepthMul", &SEARCH_REVERSE_FUTILITY_DEPTH_MUL, nullptr, 40, 160, 15},
    {"RfpMin", &SEARCH_REVERSE_FUTILITY_MIN, nullptr, 0, 80, 12},
    {"RazorDepthFactor", &SEARCH_RAZOR_DEPTH_FACTOR, nullptr, 150, 700, 80},
    {"NmpEvalDivisor", &SEARCH_NULL_MOVE_EVAL_DIVISOR, nullptr, 50, 300, 30},
    {"FutilityBase", &SEARCH_FUTILITY_BASE_MARGIN, nullptr, 60, 320, 40},
    {"FutilityDepthFactor", &SEARCH_FUTILITY_DEPTH_FACTOR, nullptr, 60, 320, 35},
    {"SingularDoubleMargin", &SEARCH_SINGULAR_DOUBLE_MARGIN, nullptr, 0, 50, 6},
    {"ProbcutMargin", &SEARCH_PROBCUT_MARGIN, nullptr, 80, 400, 45},
    {"ProbcutImprovingMargin", &SEARCH_PROBCUT_IMPROVING_MARGIN, nullptr, 0, 120, 25},
    {"QsDeltaMargin", &SEARCH_QSEARCH_DELTA_MARGIN, nullptr, 60, 320, 45},
    {"CaptureFutilityBase", &SEARCH_CAPTURE_FUTILITY_BASE, nullptr, 100, 460, 60},
    {"CaptureFutilityDepthFactor", &SEARCH_CAPTURE_FUTILITY_DEPTH_FACTOR, nullptr, 60, 300, 40},
    {"SeeCaptureMargin", &SEARCH_SEE_PRUNE_CAPTURE_MARGIN, nullptr, 40, 200, 25},
    {"SeeQuietMargin", &SEARCH_SEE_PRUNE_QUIET_MARGIN, nullptr, 5, 80, 6},
    {"QsSeeMargin", &SEARCH_QSEARCH_SEE_MARGIN, nullptr, -120, 40, 30},
    {"HistoryBonusDepth", &SEARCH_HISTORY_BONUS_DEPTH, nullptr, 80, 400, 45},
    {"HistoryBonusBias", &SEARCH_HISTORY_BONUS_BIAS, nullptr, -100, 200, 60},
    {"HistoryBonusMax", &SEARCH_HISTORY_BONUS_MAX, nullptr, 600, 3000, 350},
    {"HistoryMalusDepth", &SEARCH_HISTORY_MALUS_DEPTH, nullptr, 100, 520, 65},
    {"HistoryMalusBias", &SEARCH_HISTORY_MALUS_BIAS, nullptr, -200, 150, 70},
    {"HistoryMalusMax", &SEARCH_HISTORY_MALUS_MAX, nullptr, 800, 3800, 450},
    {"HistoryPruningMargin", &SEARCH_HISTORY_PRUNING_DEPTH_MARGIN, nullptr, 2500, 12000, 1400},
    {"LmrQuietHistoryDivisor", &SEARCH_LMR_QUIET_HISTORY_DIVISOR, nullptr, 5000, 22000, 2200},
    {"LmrCaptureHistoryDivisor", &SEARCH_LMR_CAPTURE_HISTORY_DIVISOR, nullptr, 2000, 8200, 900},
    {"CorrPawnWeight", &SEARCH_CORRECTION_HISTORY_WEIGHT, nullptr, 8, 60, 7},
    {"CorrNonpawnWeight", &SEARCH_NONPAWN_CORRECTION_WEIGHT, nullptr, 8, 60, 7},
    {"CorrMinorWeight", &SEARCH_MINOR_CORRECTION_WEIGHT, nullptr, 6, 50, 6},
    {"CorrContWeight", &SEARCH_CONT_CORRECTION_WEIGHT, nullptr, 4, 40, 6},
    {"FiftyMoveDivisor", &SEARCH_FIFTY_MOVE_DAMPING_DIVISOR, nullptr, 150, 400, 40},
    {"LmrBase100", nullptr, &SEARCH_LMR_TABLE_BASE, 40, 160, 15},
    {"LmrDivisor100", nullptr, &SEARCH_LMR_TABLE_DIVISOR, 200, 450, 30},
    {"ThreatEscape", &SEARCH_THREAT_ESCAPE_BONUS, nullptr, 0, 150, 20},
    {"ThreatEnter", &SEARCH_THREAT_ENTER_PENALTY, nullptr, 0, 150, 20},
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
    {"NmpBase", &TUNE_NMP_BASE, nullptr, 200, 700, 40},
    {"NmpDepth", &TUNE_NMP_DEPTH, nullptr, 50, 180, 12},
    {"Lmp", &TUNE_LMP, nullptr, 40, 250, 20},
    {"SingularMargin", &TUNE_SINGULAR_MARGIN, nullptr, 2, 48, 6},
    {"ContBonus", &TUNE_CONT_BONUS, nullptr, 20, 200, 20},
    {"ContDecay", &TUNE_CONT_DECAY, nullptr, 20, 150, 20},
    {"FromTo", &TUNE_FROM_TO, nullptr, 50, 400, 50},
    {"CorrRate", &TUNE_CORR_RATE, nullptr, 30, 300, 30},
    {"Victim", &TUNE_VICTIM, nullptr, 20, 200, 25},
    {"CaptureHistory", &TUNE_CAPTURE_HISTORY, nullptr, 20, 300, 35},
    {"AspGrowth", &TUNE_ASPIRATION_GROWTH, nullptr, 300, 3000, 350},
    {"TtAge", &TUNE_TT_AGE, nullptr, 1, 20, 3},
    {"TtKeep", &TUNE_TT_KEEP, nullptr, 0, 8, 1},
    {"FailLow", &TUNE_FAIL_LOW, nullptr, 0, 400, 30},
    {"FailLowMain", &TUNE_FAIL_LOW_MAIN, nullptr, 0, 200, 20},
    {"LmrCont", &TUNE_LMR_CONT, nullptr, 0, 3000, 250},
    {"IirTtGap", &TUNE_IIR_TT_GAP, nullptr, 1, 12, 1},
    {"RfpCorrection", &TUNE_RFP_CORR, nullptr, 0, 200, 25},
    {"CaptureBonus", &TUNE_CAPTURE_BONUS, nullptr, 20, 300, 25},
    {"CaptureMalus", &TUNE_CAPTURE_MALUS, nullptr, 20, 300, 25},
    {"LmrHistoryCap", &SEARCH_LMR_HISTORY_CAP, nullptr, 1, 10, 1},
    {"SingularNegative", &SEARCH_SINGULAR_NEGATIVE_EXTENSION, nullptr, 0, 5, 1},
    {"SingularMinDepth", &SEARCH_SINGULAR_EXTENSION_MIN_DEPTH, nullptr, 3, 12, 1},
    {"SingularDepth", &TUNE_SINGULAR_DEPTH, nullptr, 25, 80, 6},
    {"LmpBase", &SEARCH_LATE_MOVE_PRUNING_BASE, nullptr, 1, 10, 1},
    {"NmpMinDepth", &SEARCH_NULL_MOVE_MIN_DEPTH, nullptr, 1, 8, 1},
    {"TtCutBonus", &TUNE_TT_CUT_BONUS, nullptr, 0, 400, 30},
    {"CheckBonusSize", &TUNE_CHECK_BONUS, nullptr, 0, 40000, 2500},
    {"ThreatBonusSize", &TUNE_THREAT_BONUS, nullptr, 0, 40000, 1800},
    {"HighBlend", &TUNE_HIGH_BLEND, nullptr, 0, 1000, 40},
    {"RfpBlend", &TUNE_RFP_BLEND, nullptr, 0, 100, 17},
    {"StandPatBlend", &TUNE_STAND_PAT_BLEND, nullptr, 0, 100, 17},
    {"ContPrune", &TUNE_CONT_PRUNE, nullptr, 500, 15000, 800},
    {"VictimCredit", &TUNE_VICTIM_CREDIT, nullptr, 0, 300, 20},
    {"AlphaRaiseDepth", &TUNE_ALPHA_RAISE, nullptr, 0, 5, 1},
    {"LmpFalling", &TUNE_LMP_FALLING, nullptr, 20, 100, 10},
    {"RfpTrend", &TUNE_RFP_TREND, nullptr, 0, 250, 25},
    {"OlderPly", &TUNE_OLDER_PLY, nullptr, 0, 250, 25},
    {"CorrClamp", &TUNE_CORR_CLAMP, nullptr, 64, 1024, 64},
    {"FailLowCount", &TUNE_FAIL_LOW_COUNT, nullptr, 1, 30, 3},
    {"FailLowEval", &TUNE_FAIL_LOW_EVAL, nullptr, 0, 300, 20},
    {"FailLowPrevious", &TUNE_FAIL_LOW_PREVIOUS, nullptr, 0, 300, 20},
    {"FailLowDepth", &TUNE_FAIL_LOW_DEPTH, nullptr, 1, 12, 1},
    {"HistoryMax", &SEARCH_HISTORY_MAX, nullptr, 6000, 30000, 4000},
    {"LmrRootExtra", &SEARCH_LMR_ROOT_EXTRA_MOVES, nullptr, 0, 6, 1},
    {"EvalHistSize", &TUNE_EVAL_HIST, nullptr, 0, 400, 35},
    {"EvalHistOffset", &TUNE_EVAL_HIST_OFFSET, nullptr, -400, 400, 80},
    {"DeeperMargin", &TUNE_DEEPER_MARGIN, nullptr, 0, 150, 12},
    {"ShallowerMargin", &TUNE_SHALLOWER_MARGIN, nullptr, 0, 60, 4},
    {"AlphaRaiseMax", &TUNE_ALPHA_RAISE_MAX, nullptr, 4, 30, 3},
    {"CorrMax", &SEARCH_CORRECTION_HISTORY_MAX, nullptr, 256, 4096, 256},
    {"NmpVerifyDepth", &SEARCH_NULL_MOVE_VERIFICATION_DEPTH, nullptr, 4, 40, 4},
    {"LmrMinDepth", &SEARCH_LMR_MIN_DEPTH, nullptr, 2, 6, 1},
    {"CutNodeReduction", &SEARCH_LMR_CUT_NODE_REDUCTION, nullptr, 0, 5, 1},
    {"AttackerWeight", &TUNE_ATTACKER, nullptr, 0, 400, 50},
    {"ProbcutSee", &TUNE_PROBCUT_SEE, nullptr, 0, 200, 30},
    {"ImprovingBetaMargin", &TUNE_IMPROVING_BETA, nullptr, -200, 200, 40},
    {"EvalHistSlope", &TUNE_EVAL_HIST_SLOPE, nullptr, 50, 2000, 120},
    {"ImprovingOffset", &TUNE_IMPROVING, nullptr, -100, 100, 12},
    {"WorseningOffset", &TUNE_WORSENING, nullptr, -100, 100, 12},
    {"CheckSafe", &TUNE_CHECK_SAFE, nullptr, -400, 100, 40},
    {"EvalOrderDepth", &TUNE_EVAL_ORDER_DEPTH, nullptr, 1, 30, 2},
    {"LmrSwingScale", &TUNE_LMR_SWING, nullptr, 0, 800, 50},
    {"OddsPruneBase", &TUNE_ODDS_PRUNE, nullptr, -20000, 20000, 400},
    {"OddsRfpBase", &TUNE_ODDS_RFP, nullptr, -20000, 20000, 250},
    {"OddsRfpStretch", &TUNE_ODDS_RFP_STRETCH, nullptr, 0, 300, 20},
    {"OddsRazorBase", &TUNE_ODDS_RAZOR, nullptr, -20000, 20000, 400},
    {"OddsCapture", &TUNE_ODDS_CAP, nullptr, -10000, 10000, 400},
    {"OddsQsBase", &TUNE_ODDS_QS, nullptr, -20000, 20000, 400},
    {"OddsPruneDepth", &TUNE_ODDS_PRUNE_DEPTH, nullptr, 0, 5000, 200},
    {"OddsLmrScale", &TUNE_ODDS_LMR, nullptr, 0, 1000, 35},
    {"OddsLmrBase", &TUNE_ODDS_LMR_BASE, nullptr, -1000, 1000, 30},
    {"RazorBase", &TUNE_RAZOR_BASE, nullptr, -300, 400, 80},
    {"RfpBase", &TUNE_RFP_BASE, nullptr, -100, 100, 20},
    {"NmpEvalBase", &TUNE_NMP_EVAL, nullptr, -100, 200, 25},
    {"LmrHistoryOffset", &TUNE_LMR_HISTORY_OFFSET, nullptr, -12000, 12000, 2000},
    {"ValueKnight", &PIECE_VALUES[1], nullptr, 200, 500, 20},
    {"ValueBishop", &PIECE_VALUES[2], nullptr, 200, 500, 20},
    {"ValueRook", &PIECE_VALUES[3], nullptr, 350, 800, 30},
    {"ValueQueen", &PIECE_VALUES[4], nullptr, 600, 1500, 60},
#define SWITCH_ROW(name) {"Sw" #name, &Sw##name, nullptr, 0, 3, 0},
    SEARCH_SWITCHES(SWITCH_ROW)
#undef SWITCH_ROW
};

constexpr std::size_t tunableCount = sizeof(tunables) / sizeof(tunables[0]);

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
            if (t.step)
                t.set(std::clamp(value[i] + (SwVary ? (up[i] ? t.step : -t.step) : 0), t.min, t.max));
        }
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
        }
        set.apply();
        return true;
    }
    return false;
}

#endif
