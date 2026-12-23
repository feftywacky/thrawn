#ifndef DATAGEN_H
#define DATAGEN_H

// Training-data generation, run from the command line rather than over UCI:
//
//   thrawn datagen selfplay out <file.vf> [games N] [positions N] [seconds N]
//                           [nodes N] [hardnodes N] [seed N] [hash MB]
//                           [randomplies N] [book <file.epd>] [bookpercent N]
//                           [bookrandomplies N] [maxopen CP]
//                           [walkout <f.vf> walks N [walklen N]]
//                           [treeout <f.vf> treerate N] [pvout <f.vf> pvevery N]
//   thrawn datagen rescore  in <games.txt> out <file.vf> [games N] [positions N]
//                           [seconds N] [nodes N] [hardnodes N] [skipplies N]
//                           [hash MB]
//   thrawn datagen relabel  in <samples.vf> out <file.vf> [blend PERCENT]
//
// All write viriformat: per game a 32-byte packed start position followed by
// (move, white-relative score) pairs and a 4-byte zero terminator. One process
// is one search thread; run several processes with different seeds and
// concatenate their files.
//
// `argc`/`argv` are the arguments after "datagen". Returns the process exit code.
int datagen_main(int argc, char** argv);

#endif
