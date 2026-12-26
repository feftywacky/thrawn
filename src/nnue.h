#ifndef NNUE_H
#define NNUE_H

#include "position.h"

#include <string>

// Chimaera network inference. The architecture, file format and integer
// arithmetic are specified in thrawn-nnue/docs/chimaera_spec.md; the trainer's
// `QuantNet` (thrawn-nnue/src/net.rs) is the reference this code
// matches bit for bit.

// Loads `evalFile`, or the network embedded in the binary when it is null,
// empty or cannot be loaded.
void nnue_init(const char* evalFile);
bool nnue_loaded();

// Static evaluation of the position at pos->ply, in centipawns for the side to
// move. Accumulators are brought up to date here, not in make_move. `doubt`
// receives the network's estimate of how far off that is: the expected error of
// the win probability, in 1/1024 (0 if the network does not estimate it).
int nnue_evaluate(thrawn::Position* pos, int* doubt = nullptr);

// Starts loading the cached eval of a position that is about to be searched.
void nnue_prefetch_eval(thrawn::Position* pos);

// make_move hooks. A real move only marks the child ply as not computed: the
// accumulator is rebuilt on demand by diffing the child against the nearest
// computed ancestor, so a node that is never evaluated costs nothing.
inline void nnue_on_move(thrawn::Position* pos, int child_ply) {
    pos->nnue_stack[static_cast<std::size_t>(child_ply)].invalidate();
}
// A null move changes neither the pieces nor what they attack, so the child
// shares the parent's accumulators outright.
void nnue_on_null_move(thrawn::Position* pos, int child_ply);
// The board at ply 0 was replaced (new FEN, game move, new network).
void nnue_refresh_root(thrawn::Position* pos);

// Brings the accumulators of this position up to date without evaluating it.
// A child's update starts from its nearest computed ancestor, so a node that
// took its eval from a table does this before it searches several moves:
// otherwise each of them pays for the way from further back again.
void nnue_prepare_children(thrawn::Position* pos);

// --- Diagnostics -----------------------------------------------------------

// "eval <cp> | out <raw> | bucket <b> | nnz <n> | l1 <16 values>", computed
// through the same incremental SIMD path the search uses. Matches the
// trainer's `inspect eval` line for the same network and position.
std::string nnue_trace_line(thrawn::Position* pos);
// "w kps=.. thr=.. pk=.. ; b kps=.. thr=.. pk=..": sorted active feature
// indices of both perspectives. Matches the trainer's `inspect features`.
std::string nnue_feature_line(const thrawn::Position* pos);
// Evaluates through the search path and through a from-scratch scalar
// reference, and requires identical accumulators and identical values at every
// layer.
bool nnue_verify_position(thrawn::Position* pos, std::string* error);

struct NnueCacheStats {
    uint64_t pk_probes = 0;
    uint64_t pk_misses = 0;
};
NnueCacheStats nnue_cache_stats(const thrawn::Position* pos);

#endif
