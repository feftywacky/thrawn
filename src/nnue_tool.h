#ifndef NNUE_TOOL_H
#define NNUE_TOOL_H

#include "position.h"

#include <string>

// Developer tooling for the NNUE: parity with the trainer, verification of the
// incremental path, and speed measurement. None of it runs during a game.

// Walks the tree below `pos` with the search's own make/unmake (null moves
// included) and checks at every node that the incrementally maintained
// evaluation is bit-identical to a from-scratch scalar one. Stops after
// `max_nodes` interior nodes; `error` names the path to the first mismatch.
bool nnue_verify_tree(thrawn::Position* pos, int depth, int max_nodes, int& visited_nodes, std::string& error);

// `thrawn nnue <command>`. Positions are FENs on stdin, one per line.
//   trace              "<trace> | <fen>"     - diff against `inspect eval`
//   features           "<fen> ; <features>"  - diff against `inspect features`
//   verify [depth] [nodes]                   - nnue_verify_tree on each position
//   speed [depth]                            - evaluations per second, cache hit rates
int nnue_tool_main(int argc, char** argv);

#endif
