#ifndef TUNE_H
#define TUNE_H

// Tuning build only (make TUNE=1). The search constants marked TUNABLE in
// constants.h are UCI spin options here, so a tuner (tools/spsa.py) can play
// one set of values against another. A normal build compiles none of this.
#ifdef THRAWN_TUNE

#include <string>

// One "option name <Name> type spin default <d> min <lo> max <hi>" line each.
void tune_print_options();

// Sets the tunable called `name` (case-insensitive), clamped to its range.
// False when there is no such tunable.
bool tune_set_option(const std::string& name, const std::string& value);

// Defined in search.cpp: tables derived from tunables are rebuilt.
void tune_rebuild_tables();

#endif
#endif
