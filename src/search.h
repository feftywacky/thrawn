#ifndef SEARCH_H
#define SEARCH_H

#include <vector>
#include <array>
#include <cstdint>
#include "position.h"
#include "threading.h" // for ThreadData

/*
some notes for negamax
3 types
- fail high: causes beta cut-off
- fail low: don't increase alpha
- pv nodes: increase alpha
*/

// global node counter
extern std::atomic<uint64_t> total_nodes;

// td carries the per-thread PV arrays, killer moves and history tables.
int negamax(thrawn::Position* pos, ThreadData* td, int depth, int alpha, int beta);
int quiescence(thrawn::Position* pos, ThreadData* td, int alpha, int beta);

int isRepetition(thrawn::Position* pos);

bool side_to_move_in_check(const thrawn::Position* pos);

// Search scores are stretched (SEARCH_EVAL_SCALE_PERCENT): from centipawns to
// a score and back. Mate scores are the same in both.
int centipawns_to_score(int centipawns);
int score_to_centipawns(int score);

// Static exchange evaluation of `move` for the side making it, in piece values.
int see_value(thrawn::Position* pos, int move);

// Datagen: when set, called with every position whose static evaluation the
// search has just computed, and that evaluation (side to move's view). It may
// make and take back moves on `pos`, nothing else. Null in play.
extern void (*static_eval_observer)(thrawn::Position* pos, int value);

#endif // SEARCH_H
