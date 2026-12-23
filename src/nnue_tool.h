#ifndef NNUE_TOOL_H
#define NNUE_TOOL_H

// Developer tooling for the NNUE: parity with the trainer, verification of the
// incremental path, and speed measurement. None of it runs during a game.

// `thrawn nnue <command>`. Positions are FENs on stdin, one per line.
//   trace              "<trace> | <fen>"     - diff against `inspect eval`
//   features           "<fen> ; <features>"  - diff against `inspect features`
//   verify [depth] [nodes]                   - incremental path against from-scratch, below each position
//   speed [depth]                            - evaluations per second, cache hit rates
int nnue_tool_main(int argc, char** argv);

#endif
