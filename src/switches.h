#ifndef SWITCHES_H
#define SWITCHES_H

// Screening switches: each one turns a single candidate search change on in a
// tuning build (make TUNE=1), so one binary can play any combination against
// any other. All are off by default and compile away in a normal build.
#define SEARCH_SWITCHES(X)                                                     \
    /* ordering and history */                                                 \
    X(PawnHist) X(Cont4) X(Cont6) X(CheckBonus) X(NoKillers) X(NoCounter)      \
    X(LowPly) X(BadQuiets) X(GoodCapHist) X(ThreatHalf) X(TtCutHist)           \
    X(PrevMalus) X(FailLowBonus) X(EvalHist) X(LmrContHist) X(HighFailBonus)   \
    X(HistAge)                                                                 \
    /* reductions */                                                           \
    X(LmrFrac) X(LmrTtCapture) X(LmrCutoffs) X(LmrTtPv) X(LmrNoTtMove)         \
    X(LmrExtend) X(Deeper) X(AlphaRaise) X(Hindsight) X(LmrMore) X(LmrVictim)  \
    X(RootLmr)                                                                 \
    /* pruning */                                                              \
    X(SmallProbcut) X(ProbcutShallow) X(RfpTtMove) X(RfpTight) X(NmpMargin)    \
    X(NmpDeeper) X(FutilityBest) X(FutTight) X(CapFutTight) X(SeeQuietTight)   \
    X(SeeCapHist) X(IirTtDepth) X(TtCutNode) X(TtHighDepth) X(FailHighBlend)   \
    X(ImprovingBeta) X(PruneInCheck)                                           \
    /* extensions */                                                           \
    X(NoCheckExt) X(SingularCheck) X(Triple) X(SingularNeg3)                   \
    X(SingularDepthUp) X(SingularTight) X(MulticutScore)                       \
    /* quiescence */                                                           \
    X(QsEvasion) X(QsMoveCount) X(QsFutility) X(QsBlend)                       \
    /* table, draws and evaluation */                                          \
    X(EvalTt) X(Cuckoo) X(RepStrict) X(EpKey) X(MatScale) X(TtPvFailLow)       \
    X(KeepTtMove) X(FailLowNoMove)                                             \
    /* second set */                                                           \
    X(LmrCorr) X(RfpCorr) X(LmrEvalGap) X(LmrKiller) X(PvTtNoQs)               \
    X(SingularPvDouble) X(SingularEarly) X(IirPvMore) X(AspMid) X(CorrCont4)   \
    X(MalusDecay) X(RootOrder) X(NmpAll) X(BonusEval) X(HistPruneCont)         \
    X(CapFutHist)                                                              \
    /* third set */                                                            \
    X(EvalHistLite) X(LmrZero) X(FailLowBig) X(FailLowCap) X(RfpTtPv)          \
    X(Optimism) X(AspAvg) X(LmrTtPvGood) X(Recapture) X(ExactBonus)            \
    /* fourth set */                                                           \
    X(SecondMove) X(SingularHist) X(FutCorr) X(RfpNoHit) X(LmrTtFail)          \
    X(LmrTtScore) X(BonusTt) X(ThreatMake) X(LmrDelta) X(NoPvPrune)            \
    X(ContHistKind) X(LmrBadSee) X(TtRefresh) X(CapHistPrune) X(RazorVerify)   \
    X(PieceTo) X(QsCapHist)                                                    \
    /* fifth set */                                                            \
    X(FutHist) X(SeeQuietHist) X(OneReply) X(GoodCheckExt) X(LmrCapture)       \
    X(BonusCount) X(RfpQuad) X(NmpBlend) X(NmpNoTtCap) X(IirAll)               \
    X(LmrAllNode) X(LmrCutMore) X(LmrInCheck) X(LmrPassed) X(LmrEscape)        \
    X(ProbcutEval) X(MalusAll) X(ContInit) X(FiftyKey) X(PawnEndExt)           \
    X(QsChecks) X(SingularCutOne) X(LmpBadCap) X(CorrCap) X(AspScore)          \
    /* sixth set */                                                            \
    X(RfpThreat) X(RfpCalm) X(NmpThreat) X(IirUpper) X(Ldse) X(SingularCorr)   \
    X(SingularQuiet) X(LmrSingular) X(LmrParentCount) X(LmrBadCap)             \
    X(LmrHighEval) X(LmrContSign) X(LmrOppWorse) X(LmrUndo) X(LmrEndgame)      \
    X(TtCutBlend) X(ProbcutBlend) X(BadCapFut) X(LmpTtPv) X(QsDeltaTt)         \
    X(TrendTt) X(OrderUndo) X(OrderPassed) X(NullThreat)                       \
    /* seventh set */                                                          \
    X(QsDeltaSee) X(CapFutSee) X(TtShallowLow) X(HindsightUp) X(HindsightDown) \
    X(SingularTtPv) X(LmrTrend) X(FutStatic) X(LmrSearched) X(RecaptureOrder)  \
    X(IirNoPv) X(TtVerify) X(LmpHistory) X(TtMoveMalus) X(SingularTtHist)      \
    X(RfpParentHist) X(LmrHistDiff) X(PvTtCut) X(TtLowBonus) X(ProbcutHist)    \
    X(QsEvasionHist) X(LmrMainHist) X(EvalHistCont) X(KillerSafe)              \
    X(LmrKillerMore) X(IirDeep) X(HistPruneLmr) X(SeeCapLmr) X(GoodCapEqual)   \
    X(TtCutCapHist) X(SingularBonus)                                           \
    /* eighth set: first what happens without an old rule, then new ones */    \
    X(NoRazor) X(NoProbcut) X(NoHistPrune) X(NoPvFollow) X(NoLmrCounter)       \
    X(NoLmrCheck) X(NoNmpWorsen) X(NoNmpImprove) X(NoCutTtPv) X(NoLmrPv)       \
    X(NoLmrImprove) X(NoCapFut) X(NoSeeQuiet) X(NoTtEval) X(NoSingularTtPv)    \
    X(NoKillerReset) X(FutKeep)                                                \
    X(QsDeep) X(OldKiller) X(LmrFirstQuiet) X(LmpEval) X(FutTrend)             \
    X(RfpMalus) X(NmpMalus) X(RazorBonus) X(LmrDeepPly) X(ProbcutFew)          \
    X(ProbcutCut) X(LmrLowMalus) X(AllMalus) X(BonusFirst) X(CorrThreat)       \
    X(CorrMat) X(LmpCut) X(CheckSeeTight) X(SkipUnder) X(NmpFail)              \
    X(LmrRaised) X(LmrFirstTwo) X(HistPruneTrend) X(QsCheckSee)                \
    X(Etc) X(QsTtMove) X(OneKiller) X(FirstReduce) X(SeePins)                  \
    X(NoDepthOneHist) X(FailLowDeep)                                           \
    /* tenth set: what a few million searched moves say about quiet moves */   \
    X(FitOrder) X(FitKillers) X(EvalOrder) X(SwingTable) X(OddsPrune)          \
    X(OddsLmr) X(LmrSwing)                                                     \
    /* eleventh set: the same for whole nodes and for captures */              \
    X(OddsRfp) X(OddsRazor) X(OddsCap) X(OddsQs)                               \
    /* and more old rules taken away */                                        \
    X(ProbcutNoCorr) X(ExcludedPrune) X(NoFutility) X(NoLmp) X(NoSeeCap)       \
    X(NoIir) X(NoNegExt) X(NoDouble) X(NoMulticutBeta) X(NoQsSee) X(NoQsDelta) \
    X(NoNmpVerify) X(NoNmp) X(NoRfpWorse) X(NoRfpImprove) X(NoTtPv)            \
    X(CorrNoDraw)                                                              \
    /* twelfth set: simpler or fuller forms of the rules that won */           \
    X(LmrZeroAll) X(QsFutTt) X(NoDeeperUp) X(NoShallower) X(LmpNow)            \
    X(MulticutBlend) X(CorrRaw) X(NmpNoTtPv) X(RazorNoTtPv) X(SingularLower)   \
    X(StoreFull) X(BonusFull)                                                  \
    /* whole sets at once: rules, and numbers at their fitted values */        \
    X(All) X(More) X(SetLmr) X(SetCredit) X(SetOrder) X(SetPrune) X(SetQs)     \
    X(SetDepth) X(NumHistMax) X(NumHistSize) X(NumHistLmr) X(NumHistOrder)     \
    X(NumScale) X(NumNull) X(NumRfp) X(NumCapt) X(NumLmp) X(NumTtKeep)         \
    X(NumProbcut) X(NumSingular) X(NumIir) X(NumFailLow) X(NumCorr)            \
    X(NumBonus) X(NumMisc) X(NumMore)                                          \
    /* every fitted number on its own */                                       \
    X(AtHistoryMalusDepth) X(AtHistoryMalusMax) X(AtHistoryBonusDepth)         \
    X(AtHistoryMalusBias) X(AtLmrHistoryOffset) X(AtLmrQuietHistoryDivisor)    \
    X(AtLmrHistoryCap) X(AtFromTo) X(AtCaptureBonus) X(AtCaptureHistory)       \
    X(AtNmpMinDepth) X(AtNmpEvalBase) X(AtNmpEvalDivisor)                      \
    X(AtNmpVerifyDepth) X(AtRfpDepthMul) X(AtRfpTrend) X(AtRfpBase)            \
    X(AtRazorDepthFactor) X(AtImprovingBetaMargin) X(AtCapFutMaxDepth)         \
    X(AtCaptureFutilityBase) X(AtQsDeltaMargin) X(AtProbcutReduction)          \
    X(AtProbcutMinDepth) X(AtSingularMinDepth) X(AtSingularTtDepth)            \
    X(AtSingularNegative) X(AtSingularDoubleMargin) X(AtSingularDepth)         \
    X(AtIirTtGap) X(AtLmrRootExtra) X(AtFailLow) X(AtFailLowEval)              \
    X(AtFailLowCount) X(AtFailLowPrevious) X(AtCorrMinorWeight)                \
    X(AtCorrRate) X(AtCorrClamp) X(AtTtCutBonus) X(AtCheckSafe)                \
    X(AtThreatEscape) X(AtShallowerMargin) X(AtAlphaRaiseMax) X(AtAspGrowth)   \
    X(AtAspirationWindow) X(AtSeeQuietMargin) X(AtFiftyMoveDivisor)            \
    X(AtValueQueen) X(AtValueBishop) X(AtHighEvalMargin) X(AtSeeRecord)        \
    X(AtLmrMinDepth) X(AtLmrDivisor100) X(AtTtMoveMalusSize) X(FartherScale)   \
    X(FartherSingular) X(FartherTtKeep)                                        \
    /* moves every number a step up or down, see tune.cpp */                   \
    X(Vary)

#ifdef THRAWN_TUNE
#define DECLARE_SWITCH(name) inline int Sw##name = 0;
#else
#define DECLARE_SWITCH(name) constexpr int Sw##name = 0;
#endif
SEARCH_SWITCHES(DECLARE_SWITCH)
#undef DECLARE_SWITCH

#endif
