#include "tune.h"

#ifdef THRAWN_TUNE

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <iostream>

#include "constants.h"

namespace {

// A tunable is an int, or a real shown to the tuner in hundredths.
struct Tunable {
    const char* name;
    int* value;
    double* real;
    int min;
    int max;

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
    {"EvalScalePercent", &SEARCH_EVAL_SCALE_PERCENT, nullptr, 50, 200},
    {"AspirationWindow", &SEARCH_ASPIRATION_WINDOW_SIZE, nullptr, 4, 40},
    {"RfpDepthMul", &SEARCH_REVERSE_FUTILITY_DEPTH_MUL, nullptr, 40, 160},
    {"RfpMin", &SEARCH_REVERSE_FUTILITY_MIN, nullptr, 0, 80},
    {"RazorDepthFactor", &SEARCH_RAZOR_DEPTH_FACTOR, nullptr, 150, 700},
    {"NmpEvalDivisor", &SEARCH_NULL_MOVE_EVAL_DIVISOR, nullptr, 50, 300},
    {"FutilityBase", &SEARCH_FUTILITY_BASE_MARGIN, nullptr, 60, 320},
    {"FutilityDepthFactor", &SEARCH_FUTILITY_DEPTH_FACTOR, nullptr, 60, 320},
    {"SingularDoubleMargin", &SEARCH_SINGULAR_DOUBLE_MARGIN, nullptr, 0, 50},
    {"ProbcutMargin", &SEARCH_PROBCUT_MARGIN, nullptr, 80, 400},
    {"ProbcutImprovingMargin", &SEARCH_PROBCUT_IMPROVING_MARGIN, nullptr, 0, 120},
    {"QsDeltaMargin", &SEARCH_QSEARCH_DELTA_MARGIN, nullptr, 60, 320},
    {"CaptureFutilityBase", &SEARCH_CAPTURE_FUTILITY_BASE, nullptr, 100, 460},
    {"CaptureFutilityDepthFactor", &SEARCH_CAPTURE_FUTILITY_DEPTH_FACTOR, nullptr, 60, 300},
    {"SeeCaptureMargin", &SEARCH_SEE_PRUNE_CAPTURE_MARGIN, nullptr, 40, 200},
    {"SeeQuietMargin", &SEARCH_SEE_PRUNE_QUIET_MARGIN, nullptr, 5, 80},
    {"QsSeeMargin", &SEARCH_QSEARCH_SEE_MARGIN, nullptr, -120, 40},
    {"HistoryBonusDepth", &SEARCH_HISTORY_BONUS_DEPTH, nullptr, 80, 400},
    {"HistoryBonusBias", &SEARCH_HISTORY_BONUS_BIAS, nullptr, -100, 200},
    {"HistoryBonusMax", &SEARCH_HISTORY_BONUS_MAX, nullptr, 600, 3000},
    {"HistoryMalusDepth", &SEARCH_HISTORY_MALUS_DEPTH, nullptr, 100, 520},
    {"HistoryMalusBias", &SEARCH_HISTORY_MALUS_BIAS, nullptr, -200, 150},
    {"HistoryMalusMax", &SEARCH_HISTORY_MALUS_MAX, nullptr, 800, 3800},
    {"LmrQuietHistoryDivisor", &SEARCH_LMR_QUIET_HISTORY_DIVISOR, nullptr, 5000, 22000},
    {"LmrCaptureHistoryDivisor", &SEARCH_LMR_CAPTURE_HISTORY_DIVISOR, nullptr, 2000, 8200},
    {"CorrPawnWeight", &SEARCH_CORRECTION_HISTORY_WEIGHT, nullptr, 8, 60},
    {"CorrNonpawnWeight", &SEARCH_NONPAWN_CORRECTION_WEIGHT, nullptr, 8, 60},
    {"CorrMinorWeight", &SEARCH_MINOR_CORRECTION_WEIGHT, nullptr, 6, 50},
    {"CorrContWeight", &SEARCH_CONT_CORRECTION_WEIGHT, nullptr, 4, 40},
    {"FiftyMoveDivisor", &SEARCH_FIFTY_MOVE_DAMPING_DIVISOR, nullptr, 150, 400},
    {"LmrBase100", nullptr, &SEARCH_LMR_TABLE_BASE, 40, 160},
    {"LmrDivisor100", nullptr, &SEARCH_LMR_TABLE_DIVISOR, 200, 450},
    {"RfpThreatMargin", &SEARCH_REVERSE_FUTILITY_THREAT_MARGIN, nullptr, 0, 250},
    {"RfpCorrection", &SEARCH_REVERSE_FUTILITY_CORRECTION, nullptr, 0, 200},
    {"IirTtDepthGap", &SEARCH_IIR_TT_DEPTH_GAP, nullptr, 1, 12},
    {"FailLowBonus", &SEARCH_FAIL_LOW_BONUS, nullptr, 0, 200},
    {"FailLowFromToBonus", &SEARCH_FAIL_LOW_FROM_TO_BONUS, nullptr, 0, 200},
    {"TtCutoffBonus", &SEARCH_TT_CUTOFF_BONUS, nullptr, 0, 400},
    {"CheckBonus", &SEARCH_CHECK_BONUS, nullptr, 0, 40000},
    {"LmrResearchBonus", &SEARCH_LMR_RESEARCH_BONUS, nullptr, 0, 3000},
    {"LmrDeeperMargin", &SEARCH_LMR_DEEPER_MARGIN, nullptr, 0, 150},
    {"LmrShallowerMargin", &SEARCH_LMR_SHALLOWER_MARGIN, nullptr, 0, 60},
    {"EvalHistoryFactor", &SEARCH_EVAL_HISTORY_FACTOR, nullptr, 0, 40},
    {"EvalHistoryMax", &SEARCH_EVAL_HISTORY_MAX, nullptr, 0, 4000},
    {"LateMovePruningDepth", &SEARCH_LATE_MOVE_PRUNING_DEPTH, nullptr, 40, 160},
    {"BadCaptureFutilityBase", &SEARCH_BAD_CAPTURE_FUTILITY_BASE, nullptr, 40, 300},
    {"BadCaptureFutilityDepthFactor", &SEARCH_BAD_CAPTURE_FUTILITY_DEPTH_FACTOR, nullptr, 30, 220},
};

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
    for (const Tunable& t : tunables) {
        std::cout << "option name " << t.name << " type spin default " << t.get()
                  << " min " << t.min << " max " << t.max << "\n";
    }
}

bool tune_set_option(const std::string& name, const std::string& value) {
    for (const Tunable& t : tunables) {
        if (!same_name(name, t.name))
            continue;
        if (!value.empty())
            t.set(std::clamp(std::atoi(value.c_str()), t.min, t.max));
        tune_rebuild_tables();
        return true;
    }
    return false;
}

#endif
