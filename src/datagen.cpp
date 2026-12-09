#include "datagen.h"

#include "bitboard.h"
#include "bitboard_helpers.h"
#include "constants.h"
#include "evaluation.h"
#include "fen.h"
#include "globals.h"
#include "move_generator.h"
#include "move_helpers.h"
#include "position.h"
#include "search.h"
#include "threading.h"
#include "timeman.h"
#include "transposition_table.h"
#include "uci.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------

struct Options {
    std::string mode;
    std::string out;
    std::string in;
    std::string book;

    std::uint64_t games = 0;       // stop after this many written games (0 = no limit)
    std::uint64_t positions = 0;   // stop after this many written positions (0 = no limit)
    std::uint64_t seconds = 0;     // stop after this much wall time (0 = no limit)
    std::uint64_t softNodes = 5000;
    std::uint64_t hardNodes = 0;   // 0 = 20 x softNodes
    std::uint64_t seed = 1;
    int hashMb = 16;

    // Openings. Startpos games play `randomPlies` (+1 for every other game, so
    // both colours get the first searched move) uniformly random legal moves;
    // book games start from a book position and play `bookRandomPlies`.
    int randomPlies = 8;
    int bookRandomPlies = 2;
    int bookPercent = 50;
    // An opening whose first search is further from level than this is dropped.
    int maxOpeningScore = 300;

    // Adjudication, in engine centipawns.
    int winAdjScore = 3000;
    int winAdjPlies = 4;
    int drawAdjScore = 10;
    int drawAdjPlies = 16;
    int drawAdjMinPly = 80;
    int maxPlies = 400;

    // rescore: plies at the start of each game to replay without recording.
    int skipPlies = 12;

    // selfplay: random walks off the game, see "Random walks" below. `walks`
    // per game position that is at least `walkMinPly` plies into the game and
    // scored within `walkMaxScore` of level; each up to `walkLength` positions.
    std::string walkOut;
    int walks = 0;
    int walkLength = 3;
    int walkMaxScore = 600;
    int walkMinPly = 15;

    // selfplay: tree samples, see "Tree samples" below. Every `treeRate`-th
    // static evaluation of a search goes to `treeOut`, for the same game
    // positions that get walks.
    std::string treeOut;
    int treeRate = 0;

    // selfplay: PV lines, see "PV lines" below, for every `pvEvery`-th of the
    // game positions that get walks.
    std::string pvOut;
    int pvEvery = 0;

    // relabel: percentage of the static evaluation in the new score; the rest
    // is the score already in the file.
    int blend = 100;

    int reportEvery = 100;
};

bool parse_options(int argc, char** argv, Options& o, std::string& error) {
    if (argc < 1) {
        error = "missing mode (selfplay | rescore | relabel)";
        return false;
    }
    o.mode = argv[0];

    for (int i = 1; i < argc; i += 2) {
        const std::string key = argv[i];
        if (i + 1 >= argc) {
            error = "option '" + key + "' needs a value";
            return false;
        }
        const char* value = argv[i + 1];
        const auto u64 = [&] { return static_cast<std::uint64_t>(std::strtoull(value, nullptr, 10)); };
        const auto i32 = [&] { return std::atoi(value); };

        if (key == "out") o.out = value;
        else if (key == "in") o.in = value;
        else if (key == "book") o.book = value;
        else if (key == "games") o.games = u64();
        else if (key == "positions") o.positions = u64();
        else if (key == "seconds") o.seconds = u64();
        else if (key == "nodes") o.softNodes = u64();
        else if (key == "hardnodes") o.hardNodes = u64();
        else if (key == "seed") o.seed = u64();
        else if (key == "hash") o.hashMb = i32();
        else if (key == "randomplies") o.randomPlies = i32();
        else if (key == "bookrandomplies") o.bookRandomPlies = i32();
        else if (key == "bookpercent") o.bookPercent = i32();
        else if (key == "maxopen") o.maxOpeningScore = i32();
        else if (key == "winadjscore") o.winAdjScore = i32();
        else if (key == "winadjplies") o.winAdjPlies = i32();
        else if (key == "drawadjscore") o.drawAdjScore = i32();
        else if (key == "drawadjplies") o.drawAdjPlies = i32();
        else if (key == "drawadjminply") o.drawAdjMinPly = i32();
        else if (key == "maxplies") o.maxPlies = i32();
        else if (key == "skipplies") o.skipPlies = i32();
        else if (key == "walkout") o.walkOut = value;
        else if (key == "walks") o.walks = i32();
        else if (key == "walklen") o.walkLength = i32();
        else if (key == "walkmaxscore") o.walkMaxScore = i32();
        else if (key == "walkminply") o.walkMinPly = i32();
        else if (key == "treeout") o.treeOut = value;
        else if (key == "treerate") o.treeRate = i32();
        else if (key == "pvout") o.pvOut = value;
        else if (key == "pvevery") o.pvEvery = i32();
        else if (key == "blend") o.blend = i32();
        else if (key == "report") o.reportEvery = i32();
        else {
            error = "unknown option '" + key + "'";
            return false;
        }
    }

    if (o.out.empty()) {
        error = "missing 'out <file>'";
        return false;
    }
    if (o.softNodes == 0) {
        error = "'nodes' must be positive";
        return false;
    }
    if (o.walks > 0 && o.walkOut.empty()) {
        error = "'walks' needs 'walkout <file>'";
        return false;
    }
    if (o.treeRate > 0 && o.treeOut.empty()) {
        error = "'treerate' needs 'treeout <file>'";
        return false;
    }
    o.treeRate = std::max(o.treeRate, 0);
    if (o.pvEvery > 0 && o.pvOut.empty()) {
        error = "'pvevery' needs 'pvout <file>'";
        return false;
    }
    o.pvEvery = std::max(o.pvEvery, 0);
    o.blend = std::clamp(o.blend, 0, 100);
    o.walks = std::clamp(o.walks, 0, 64);
    o.walkLength = std::clamp(o.walkLength, 1, 32);
    if (o.hardNodes == 0)
        o.hardNodes = o.softNodes * 20;
    o.hashMb = std::clamp(o.hashMb, TT_MIN_MB, TT_MAX_MB);
    o.maxPlies = std::clamp(o.maxPlies, 1, 500);
    o.reportEvery = std::max(1, o.reportEvery);
    return true;
}

// ---------------------------------------------------------------------------
// Random numbers (splitmix64)
// ---------------------------------------------------------------------------

struct Rng {
    std::uint64_t state;

    // The seed goes through the output mixer before it becomes the state. The
    // generator steps its state by a constant, so a state that is linear in
    // the seed makes seed s + 1 the stream of seed s one draw later: runs with
    // neighbouring seeds then fall into step and play the same games.
    explicit Rng(std::uint64_t seed) : state(seed) { state = next(); }

    std::uint64_t next() {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    // Uniform in [0, n). The modulo bias is below 2^-32 for the small n used here.
    std::uint32_t below(std::uint32_t n) {
        return static_cast<std::uint32_t>((next() >> 32) % n);
    }
};

// ---------------------------------------------------------------------------
// Position helpers
// ---------------------------------------------------------------------------

bool in_check(const thrawn::Position* pos) {
    const int side = pos->colour_to_move;
    const uint64_t king = pos->piece_bitboards[side == white ? K : k];
    return king != 0 && is_square_under_attack(pos, get_lsb_index(king), side ^ 1);
}

int legal_moves(thrawn::Position* pos, int* out) {
    MoveList moves;
    generate_moves(pos, all_moves, moves);

    int count = 0;
    for (int move : moves) {
        pos->ply++;
        if (make_move_for_perft(pos, move, pos->ply)) {
            out[count++] = move;
            unmake_move(pos, pos->ply);
        }
        pos->ply--;
    }
    return count;
}

// Lone kings, or a single minor piece against a lone king.
bool insufficient_material(const thrawn::Position* pos) {
    const auto& bb = pos->piece_bitboards;
    if (bb[P] | bb[p] | bb[R] | bb[r] | bb[Q] | bb[q])
        return false;
    return count_bits(bb[N] | bb[B] | bb[n] | bb[b]) <= 1;
}

// A game in progress: the position plus what the 50-move/repetition rules and
// the viriformat header need that Position does not track itself.
struct GameState {
    thrawn::Position* pos;
    std::vector<std::uint64_t> keys;   // positions since the last irreversible move
    int ply = 0;                       // plies from the start of the game (startpos = 0)

    void reset_keys() {
        keys.clear();
        keys.push_back(pos->zobristKey);
    }

    // Same bookkeeping as uci_parse_position, so the search sees the game
    // history exactly as it does in a real game.
    void play(int move) {
        pos->repetition_index++;
        pos->repetition_table[pos->repetition_index] = pos->zobristKey;
        make_root_move(pos, move, all_moves);
        if (pos->fifty_move == 0) {
            pos->repetition_index = 0;
            pos->repetition_table[0] = pos->zobristKey;
            keys.clear();
        }
        keys.push_back(pos->zobristKey);
        ++ply;
    }

    bool threefold() const {
        int seen = 0;
        for (std::uint64_t key : keys)
            seen += key == pos->zobristKey;
        return seen >= 3;
    }
};

// Plies from the start of the game implied by a FEN's fullmove field.
int fen_start_ply(const std::string& fen) {
    std::istringstream stream(fen);
    std::string board, stm, castling, ep;
    int halfmove = 0;
    int fullmove = 1;
    stream >> board >> stm >> castling >> ep >> halfmove >> fullmove;
    fullmove = std::max(1, fullmove);
    return (fullmove - 1) * 2 + (stm == "b" ? 1 : 0);
}

// ---------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------

struct SearchOutcome {
    int move = 0;
    int score = 0;   // side to move's view, engine centipawns
    int depth = 0;
};

// One node-limited search of `game`, on a scratch copy so an aborted search
// cannot leave the game position mid-line. Runs the engine's ordinary
// iterative deepening on the main thread slot.
SearchOutcome run_search(const thrawn::Position* game, thrawn::Position* scratch,
                         const Options& options) {
    *scratch = *game;
    scratch->ply = 0;

    total_nodes.store(0, std::memory_order_relaxed);
    stopped.store(0, std::memory_order_relaxed);
    main_completed_depth.store(0, std::memory_order_relaxed);
    timeMan.clear();
    timeMan.start = get_time_ms();
    tt->incrementAge();
    threadDatas[0].resetThreadData();

    search_soft_nodes = options.softNodes;
    search_hard_nodes = options.hardNodes;
    smp_worker_thread_func(scratch, 0, MAX_DEPTH);
    stopped.store(0, std::memory_order_relaxed);

    const ThreadData& td = threadDatas[0];
    SearchOutcome outcome;
    outcome.depth = td.final_depth;
    outcome.score = td.final_score;
    outcome.move = td.pv_length[0] > 0 ? td.pv_table[0][0] : 0;
    return outcome;
}

void new_game() {
    tt->reset();
    threadDatas[0].clearHistory();
    previous_root_score = TM_SCORE_UNKNOWN;
}

// ---------------------------------------------------------------------------
// viriformat
// ---------------------------------------------------------------------------
// Squares are a1 = 0 .. h8 = 63 there and a8 = 0 .. h1 = 63 here: sq ^ 56.

constexpr std::uint8_t kWdlBlackWin = 0;
constexpr std::uint8_t kWdlDraw = 1;
constexpr std::uint8_t kWdlWhiteWin = 2;
constexpr int kWdlOffset = 30;

void put_u16(std::vector<std::uint8_t>& out, std::uint16_t value) {
    out.push_back(static_cast<std::uint8_t>(value & 0xFF));
    out.push_back(static_cast<std::uint8_t>(value >> 8));
}

// The 32-byte marlinformat PackedBoard: occupancy u64, 32 piece nibbles in
// ascending square order, stm|ep, halfmove clock, fullmove u16, eval i16, wdl,
// extra. Rooks that still carry a castling right use piece code 6.
void pack_board(const thrawn::Position* pos, int gamePly, std::vector<std::uint8_t>& out) {
    std::uint8_t code[64];
    std::uint64_t occupancy = 0;

    for (int piece = P; piece <= k; ++piece) {
        const std::uint8_t colour = piece >= p ? 8 : 0;
        for (uint64_t bb = pos->piece_bitboards[piece]; bb; bb &= bb - 1) {
            const int square = get_lsb_index(bb) ^ 56;
            occupancy |= 1ULL << square;
            code[square] = static_cast<std::uint8_t>(piece % 6) | colour;
        }
    }

    constexpr std::uint8_t unmovedRook = 6;
    if (pos->castle_rights & wks) code[h1 ^ 56] = unmovedRook;
    if (pos->castle_rights & wqs) code[a1 ^ 56] = unmovedRook;
    if (pos->castle_rights & bks) code[h8 ^ 56] = unmovedRook | 8;
    if (pos->castle_rights & bqs) code[a8 ^ 56] = unmovedRook | 8;

    for (int i = 0; i < 8; ++i)
        out.push_back(static_cast<std::uint8_t>(occupancy >> (8 * i)));

    std::uint8_t nibbles[16] = {};
    int index = 0;
    for (std::uint64_t bb = occupancy; bb; bb &= bb - 1) {
        const int square = get_lsb_index(bb);
        nibbles[index / 2] |= static_cast<std::uint8_t>(code[square] << ((index % 2) * 4));
        ++index;
    }
    out.insert(out.end(), nibbles, nibbles + 16);

    const int ep = pos->enpassant == null_sq ? 64 : (pos->enpassant ^ 56);
    out.push_back(static_cast<std::uint8_t>((pos->colour_to_move << 7) | ep));
    out.push_back(static_cast<std::uint8_t>(std::min(pos->fifty_move, 255)));
    put_u16(out, static_cast<std::uint16_t>(gamePly / 2 + 1));
    put_u16(out, 0);            // eval: unused in the game header
    out.push_back(kWdlDraw);    // wdl: patched once the game is decided
    out.push_back(0);           // extra
}

// from | to << 6 | promo << 12 | flag << 14. Castling is king-takes-own-rook.
std::uint16_t to_viri_move(int move) {
    const int from = get_move_source(move) ^ 56;
    int to = get_move_target(move) ^ 56;
    std::uint16_t flags = 0;

    if (get_is_move_castling(move)) {
        to = to > from ? (from | 7) : (from & ~7);
        flags = 0x8000;
    } else if (get_is_move_enpassant(move)) {
        flags = 0x4000;
    } else if (get_promoted_piece(move)) {
        const int type = get_promoted_piece(move) % 6;   // N=1 B=2 R=3 Q=4
        flags = static_cast<std::uint16_t>(0xC000 | ((type - 1) << 12));
    }

    return static_cast<std::uint16_t>(from | (to << 6) | flags);
}

struct GameRecord {
    std::vector<std::uint8_t> bytes;
    std::uint64_t positions = 0;

    void begin(const thrawn::Position* pos, int gamePly) {
        bytes.clear();
        positions = 0;
        pack_board(pos, gamePly, bytes);
    }

    void add(const thrawn::Position* pos, int move, int scoreStm) {
        const int whiteScore = pos->colour_to_move == white ? scoreStm : -scoreStm;
        put_u16(bytes, to_viri_move(move));
        put_u16(bytes, static_cast<std::uint16_t>(
                           static_cast<std::int16_t>(std::clamp(whiteScore, -32000, 32000))));
        ++positions;
    }

    bool write(std::FILE* file, std::uint8_t wdl) {
        bytes[kWdlOffset] = wdl;
        bytes.insert(bytes.end(), 4, 0);
        const bool ok = std::fwrite(bytes.data(), 1, bytes.size(), file) == bytes.size() &&
                        std::fflush(file) == 0;
        return ok;
    }
};

// ---------------------------------------------------------------------------
// Random walks
// ---------------------------------------------------------------------------
// A search score costs hundreds of nodes, and a network that has seen few
// positions gains more from new positions than from deeper labels on the ones
// it has. A walk leaves the game by one random legal move and goes on with
// random quiet moves; every quiet position on it is recorded with the
// network's static evaluation, which costs one evaluation.
//
// Each walk is a viriformat game of its own, starting at the game position.
// Its first entry is that position, which the game file already holds with a
// search score, so it carries a score no trainer keeps. Walks go to their own
// file: whoever trains can take them or leave them.

constexpr int kUnlabelled = 32000;

bool quiet_move(int move) {
    return !get_is_capture_move(move) && !get_promoted_piece(move) &&
           !get_is_move_enpassant(move);
}

// A static evaluation is only asked for in quiet positions: not in check, and
// nothing to win by a capture or a promotion. Fills `quiet` with the legal
// quiet moves of such a position and returns their number; -1 for a position
// that is not quiet. Makes and takes back moves on `pos`.
int quiet_moves(thrawn::Position* pos, int* quiet) {
    if (in_check(pos))
        return -1;
    int moves[MAX_GENERATED_MOVES];
    const int count = legal_moves(pos, moves);
    int quietCount = 0;
    for (int i = 0; i < count; ++i) {
        if (quiet_move(moves[i]))
            quiet[quietCount++] = moves[i];
        else if (get_promoted_piece(moves[i]) || see_value(pos, moves[i]) > 0)
            return -1;
    }
    return quietCount;
}

// Plays one walk from `pos` (the game position, at ply 0) and takes every move
// back. `first` is the legal move that leaves the game. Returns the number of
// evaluated positions added to `walk`; with none, `walk` is not worth writing.
int random_walk(thrawn::Position* pos, int gamePly, int first, int length, Rng& rng,
                GameRecord& walk) {
    walk.begin(pos, gamePly);
    walk.add(pos, first, kUnlabelled);

    int quiet[MAX_GENERATED_MOVES];
    int made = 0;
    int evaluated = 0;
    int next = first;

    for (int step = 0; step < length; ++step) {
        pos->ply++;
        if (!make_move(pos, next, all_moves, pos->ply)) {
            pos->ply--;
            break;
        }
        ++made;

        const int quietCount = quiet_moves(pos, quiet);
        if (quietCount <= 0)
            break;

        next = quiet[rng.below(static_cast<std::uint32_t>(quietCount))];
        walk.add(pos, next, evaluate(pos));
        ++evaluated;
    }

    for (; made > 0; --made) {
        unmake_move(pos, pos->ply);
        pos->ply--;
    }
    return evaluated;
}

// ---------------------------------------------------------------------------
// PV lines
// ---------------------------------------------------------------------------
// The principal variation of a search is the play it expects: positions as
// sensible as the game's own, most of which the game never reaches. A PV line
// is a viriformat game from the searched position along the PV. Every
// position after the first carries its static evaluation; positions in check
// carry the unlabelled score, and those whose PV move is a capture are left to
// the trainer's filter, exactly like game positions.

constexpr int kMaxPvLine = 16;

// Plays the line on `pos` (the game position, at ply 0) and takes it back.
// Returns the number of evaluated positions added to `line`.
int pv_line(thrawn::Position* pos, int gamePly, const int* pv, int pvLength, GameRecord& line) {
    line.begin(pos, gamePly);

    int moves[MAX_GENERATED_MOVES];
    int made = 0;
    int evaluated = 0;
    for (int i = 0; i < pvLength && i < kMaxPvLine; ++i) {
        // A PV can end in moves of an iteration that was cut short.
        const int count = legal_moves(pos, moves);
        if (std::find(moves, moves + count, pv[i]) == moves + count)
            break;
        if (i == 0 || in_check(pos)) {
            line.add(pos, pv[i], kUnlabelled);
        } else {
            line.add(pos, pv[i], evaluate(pos));
            ++evaluated;
        }
        pos->ply++;
        if (!make_move(pos, pv[i], all_moves, pos->ply)) {
            std::fprintf(stderr, "datagen: a legal PV move could not be made\n");
            std::abort();
        }
        ++made;
    }

    // The end of the line, with a quiet move to carry it.
    if (made > 0) {
        int quiet[MAX_GENERATED_MOVES];
        if (quiet_moves(pos, quiet) > 0) {
            line.add(pos, quiet[0], evaluate(pos));
            ++evaluated;
        }
    }

    for (; made > 0; --made) {
        unmake_move(pos, pos->ply);
        pos->ply--;
    }
    return evaluated;
}

// The walks of the game being played, held back until its result is known.
struct WalkBuffer {
    std::vector<std::uint8_t> bytes;
    std::vector<std::size_t> starts;
    std::uint64_t positions = 0;

    void clear() {
        bytes.clear();
        starts.clear();
        positions = 0;
    }

    void append(const GameRecord& walk, int evaluated) {
        starts.push_back(bytes.size());
        bytes.insert(bytes.end(), walk.bytes.begin(), walk.bytes.end());
        bytes.insert(bytes.end(), 4, 0);
        positions += static_cast<std::uint64_t>(evaluated);
    }

    bool write(std::FILE* file, std::uint8_t wdl) {
        if (bytes.empty())
            return true;
        for (std::size_t start : starts)
            bytes[start + kWdlOffset] = wdl;
        return std::fwrite(bytes.data(), 1, bytes.size(), file) == bytes.size() &&
               std::fflush(file) == 0;
    }
};

// ---------------------------------------------------------------------------
// Tree samples
// ---------------------------------------------------------------------------
// The positions a search evaluates are the positions a network is asked about
// in play, and the search has already paid for those evaluations. Every
// `treeRate`-th one that is quiet is kept, as a viriformat game of one entry:
// the position, a quiet move to satisfy the format, and the evaluation.

struct TreeSampler {
    int rate = 0;
    std::uint64_t evaluations = 0;
    int rootGamePly = 0;      // game ply of the position being searched
    GameRecord record;
    WalkBuffer search;        // samples of the search in progress
};

TreeSampler treeSampler;

void observe_static_eval(thrawn::Position* pos, int value) {
    TreeSampler& sampler = treeSampler;
    if (++sampler.evaluations % static_cast<std::uint64_t>(sampler.rate) != 0)
        return;
    // The root is in the game file with its search score.
    if (pos->ply == 0 || pos->ply >= MAX_DEPTH - 2)
        return;
    int quiet[MAX_GENERATED_MOVES];
    if (quiet_moves(pos, quiet) <= 0)
        return;
    sampler.record.begin(pos, sampler.rootGamePly + pos->ply);
    sampler.record.add(pos, quiet[0], value);
    sampler.search.append(sampler.record, 1);
}

// ---------------------------------------------------------------------------
// Progress
// ---------------------------------------------------------------------------

struct Stats {
    std::uint64_t games = 0;
    std::uint64_t positions = 0;
    std::uint64_t discarded = 0;
    std::uint64_t whiteWins = 0;
    std::uint64_t draws = 0;
    std::uint64_t blackWins = 0;
    std::uint64_t nodes = 0;
    std::uint64_t walkPositions = 0;
    std::uint64_t treePositions = 0;
    std::uint64_t pvPositions = 0;
    std::int64_t start = 0;

    void count(std::uint8_t wdl, std::uint64_t gamePositions) {
        ++games;
        positions += gamePositions;
        whiteWins += wdl == kWdlWhiteWin;
        draws += wdl == kWdlDraw;
        blackWins += wdl == kWdlBlackWin;
    }

    double seconds() const {
        return std::max<std::int64_t>(1, get_time_ms() - start) / 1000.0;
    }

    void print(const char* tag) const {
        const double elapsed = seconds();
        std::printf("%s games %llu positions %llu discarded %llu  W/D/L %llu/%llu/%llu  "
                    "%.0f pos/s  %.0f knps  %.0f s",
                    tag,
                    static_cast<unsigned long long>(games),
                    static_cast<unsigned long long>(positions),
                    static_cast<unsigned long long>(discarded),
                    static_cast<unsigned long long>(whiteWins),
                    static_cast<unsigned long long>(draws),
                    static_cast<unsigned long long>(blackWins),
                    positions / elapsed, nodes / elapsed / 1000.0, elapsed);
        if (walkPositions != 0)
            std::printf("  walk positions %llu", static_cast<unsigned long long>(walkPositions));
        if (treePositions != 0)
            std::printf("  tree positions %llu", static_cast<unsigned long long>(treePositions));
        if (pvPositions != 0)
            std::printf("  pv positions %llu", static_cast<unsigned long long>(pvPositions));
        std::printf("\n");
        std::fflush(stdout);
    }
};

bool limit_reached(const Options& o, const Stats& s) {
    return (o.games != 0 && s.games >= o.games) ||
           (o.positions != 0 && s.positions >= o.positions) ||
           (o.seconds != 0 && s.seconds() >= static_cast<double>(o.seconds));
}

// ---------------------------------------------------------------------------
// Self-play
// ---------------------------------------------------------------------------

std::vector<std::string> load_book(const std::string& path) {
    std::vector<std::string> lines;
    std::ifstream file(path);
    std::string line;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (!line.empty())
            lines.push_back(line);
    }
    return lines;
}

// Sets `game` to a fresh opening. False if the random moves ran into a
// position with no legal move.
bool setup_opening(GameState& game, const Options& o, const std::vector<std::string>& book,
                   Rng& rng, std::uint64_t gameIndex) {
    const bool fromBook = !book.empty() && static_cast<int>(rng.below(100)) < o.bookPercent;

    int randomPlies;
    if (fromBook) {
        const std::string& fen = book[rng.below(static_cast<std::uint32_t>(book.size()))];
        parse_fen(game.pos, fen.c_str());
        game.ply = fen_start_ply(fen);
        randomPlies = o.bookRandomPlies;
    } else {
        parse_fen(game.pos, start_position);
        game.ply = 0;
        randomPlies = o.randomPlies + static_cast<int>(gameIndex & 1);
    }
    game.reset_keys();

    int moves[MAX_GENERATED_MOVES];
    for (int i = 0; i < randomPlies; ++i) {
        const int count = legal_moves(game.pos, moves);
        if (count == 0)
            return false;
        game.play(moves[rng.below(static_cast<std::uint32_t>(count))]);
    }
    return true;
}

int run_selfplay(const Options& o) {
    std::vector<std::string> book;
    if (!o.book.empty()) {
        book = load_book(o.book);
        if (book.empty()) {
            std::fprintf(stderr, "datagen: no positions in book '%s'\n", o.book.c_str());
            return 1;
        }
    }

    std::FILE* file = std::fopen(o.out.c_str(), "ab");
    if (file == nullptr) {
        std::fprintf(stderr, "datagen: cannot open '%s' for writing\n", o.out.c_str());
        return 1;
    }

    std::FILE* walkFile = nullptr;
    if (o.walks > 0) {
        walkFile = std::fopen(o.walkOut.c_str(), "ab");
        if (walkFile == nullptr) {
            std::fprintf(stderr, "datagen: cannot open '%s' for writing\n", o.walkOut.c_str());
            std::fclose(file);
            return 1;
        }
    }

    std::FILE* treeFile = nullptr;
    if (o.treeRate > 0) {
        treeFile = std::fopen(o.treeOut.c_str(), "ab");
        if (treeFile == nullptr) {
            std::fprintf(stderr, "datagen: cannot open '%s' for writing\n", o.treeOut.c_str());
            std::fclose(file);
            if (walkFile != nullptr)
                std::fclose(walkFile);
            return 1;
        }
        treeSampler.rate = o.treeRate;
    }
    WalkBuffer treeBuffer;

    std::FILE* pvFile = nullptr;
    if (o.pvEvery > 0) {
        pvFile = std::fopen(o.pvOut.c_str(), "ab");
        if (pvFile == nullptr) {
            std::fprintf(stderr, "datagen: cannot open '%s' for writing\n", o.pvOut.c_str());
            std::fclose(file);
            if (walkFile != nullptr)
                std::fclose(walkFile);
            if (treeFile != nullptr)
                std::fclose(treeFile);
            return 1;
        }
    }
    WalkBuffer pvBuffer;
    std::uint64_t pvCandidates = 0;

    Rng rng(o.seed);
    // The walks draw from a stream of their own, so the games of a seed are
    // the same games with or without them.
    Rng walkRng(o.seed ^ 0xA5A5A5A55A5A5A5AULL);
    auto scratch = std::make_unique<thrawn::Position>();
    GameState game{pos, {}, 0};
    GameRecord record;
    GameRecord walk;
    WalkBuffer walkBuffer;
    Stats stats;
    stats.start = get_time_ms();
    std::uint64_t gameIndex = 0;
    int moves[MAX_GENERATED_MOVES];

    std::printf("datagen selfplay: seed %llu nodes %llu/%llu book %zu positions -> %s\n",
                static_cast<unsigned long long>(o.seed),
                static_cast<unsigned long long>(o.softNodes),
                static_cast<unsigned long long>(o.hardNodes), book.size(), o.out.c_str());
    std::fflush(stdout);

    while (!limit_reached(o, stats)) {
        ++gameIndex;
        new_game();
        if (!setup_opening(game, o, book, rng, gameIndex)) {
            ++stats.discarded;
            continue;
        }

        record.begin(game.pos, game.ply);
        walkBuffer.clear();
        treeBuffer.clear();
        pvBuffer.clear();
        std::uint8_t wdl = kWdlDraw;
        bool decided = false;
        bool discard = false;
        int winStreak = 0;
        int winSign = 0;
        int drawStreak = 0;

        for (int played = 0; played < o.maxPlies; ++played) {
            const int stm = game.pos->colour_to_move;

            const int legalCount = legal_moves(game.pos, moves);
            if (legalCount == 0) {
                if (in_check(game.pos))
                    wdl = stm == white ? kWdlBlackWin : kWdlWhiteWin;
                decided = true;
                break;
            }
            if (game.pos->fifty_move >= 100 || insufficient_material(game.pos) ||
                game.threefold()) {
                decided = true;
                break;
            }

            if (treeFile != nullptr) {
                treeSampler.rootGamePly = game.ply;
                treeSampler.search.clear();
                static_eval_observer = observe_static_eval;
            }
            const SearchOutcome search = run_search(game.pos, scratch.get(), o);
            static_eval_observer = nullptr;
            stats.nodes += static_cast<std::uint64_t>(threadDatas[0].nodes);
            if (search.move == 0) {
                discard = true;
                break;
            }
            if (played == 0 && std::abs(search.score) > o.maxOpeningScore) {
                discard = true;
                break;
            }

            record.add(game.pos, search.move, search.score);

            const bool nearLevel = game.ply >= o.walkMinPly &&
                                   std::abs(search.score) <= o.walkMaxScore;
            if (treeFile != nullptr && nearLevel) {
                treeBuffer.starts.reserve(treeBuffer.starts.size() + treeSampler.search.starts.size());
                for (std::size_t start : treeSampler.search.starts)
                    treeBuffer.starts.push_back(treeBuffer.bytes.size() + start);
                treeBuffer.bytes.insert(treeBuffer.bytes.end(), treeSampler.search.bytes.begin(),
                                        treeSampler.search.bytes.end());
                treeBuffer.positions += treeSampler.search.positions;
            }

            const bool wantPv = pvFile != nullptr && nearLevel &&
                                pvCandidates++ % static_cast<std::uint64_t>(o.pvEvery) == 0;
            const bool wantWalks = o.walks > 0 && legalCount >= 2 && nearLevel;
            if (wantPv || wantWalks) {
                *scratch = *game.pos;
                scratch->ply = 0;
            }
            if (wantPv) {
                const ThreadData& td = threadDatas[0];
                const int evaluated = pv_line(scratch.get(), game.ply, td.pv_table[0].data(),
                                              td.pv_length[0], walk);
                if (evaluated > 0)
                    pvBuffer.append(walk, evaluated);
                if (scratch->zobristKey != game.pos->zobristKey || scratch->ply != 0) {
                    std::fprintf(stderr, "datagen: a PV line did not return to the game\n");
                    std::abort();
                }
            }

            if (wantWalks) {
                // Each walk leaves by a different move, none by the game's own:
                // the candidates are drawn without replacement from the front.
                int candidates = legalCount;
                for (int i = 0; i < candidates; ++i) {
                    if (moves[i] == search.move) {
                        std::swap(moves[i], moves[--candidates]);
                        break;
                    }
                }
                for (int i = 0; i < o.walks && candidates > 0; ++i) {
                    const int pick = static_cast<int>(
                        walkRng.below(static_cast<std::uint32_t>(candidates)));
                    const int first = moves[pick];
                    std::swap(moves[pick], moves[--candidates]);
                    const int evaluated = random_walk(scratch.get(), game.ply, first,
                                                      o.walkLength, walkRng, walk);
                    if (evaluated > 0)
                        walkBuffer.append(walk, evaluated);
                    if (scratch->zobristKey != game.pos->zobristKey || scratch->ply != 0) {
                        std::fprintf(stderr, "datagen: a walk did not return to the game\n");
                        std::abort();
                    }
                }
            }

            const int whiteScore = stm == white ? search.score : -search.score;
            const int sign = whiteScore > 0 ? 1 : -1;

            // A found mate decides the game outright.
            if (std::abs(whiteScore) >= mateScore) {
                wdl = sign > 0 ? kWdlWhiteWin : kWdlBlackWin;
                decided = true;
                break;
            }

            if (std::abs(whiteScore) >= o.winAdjScore) {
                winStreak = sign == winSign ? winStreak + 1 : 1;
                winSign = sign;
                if (winStreak >= o.winAdjPlies) {
                    wdl = sign > 0 ? kWdlWhiteWin : kWdlBlackWin;
                    decided = true;
                    break;
                }
            } else {
                winStreak = 0;
                winSign = 0;
            }

            if (game.ply >= o.drawAdjMinPly && std::abs(whiteScore) <= o.drawAdjScore) {
                if (++drawStreak >= o.drawAdjPlies) {
                    decided = true;
                    break;
                }
            } else {
                drawStreak = 0;
            }

            game.play(search.move);
        }

        // Running into maxPlies undecided is a draw.
        (void)decided;

        if (discard || record.positions == 0) {
            ++stats.discarded;
            continue;
        }

        const std::uint64_t gamePositions = record.positions;
        if (!record.write(file, wdl) ||
            (walkFile != nullptr && !walkBuffer.write(walkFile, wdl)) ||
            (treeFile != nullptr && !treeBuffer.write(treeFile, wdl)) ||
            (pvFile != nullptr && !pvBuffer.write(pvFile, wdl))) {
            std::fprintf(stderr, "datagen: write to '%s' failed\n", o.out.c_str());
            std::fclose(file);
            if (walkFile != nullptr)
                std::fclose(walkFile);
            if (treeFile != nullptr)
                std::fclose(treeFile);
            if (pvFile != nullptr)
                std::fclose(pvFile);
            return 1;
        }
        stats.count(wdl, gamePositions);
        stats.walkPositions += walkBuffer.positions;
        stats.treePositions += treeBuffer.positions;
        stats.pvPositions += pvBuffer.positions;
        if (stats.games % static_cast<std::uint64_t>(o.reportEvery) == 0)
            stats.print("datagen");
    }

    std::fclose(file);
    if (walkFile != nullptr)
        std::fclose(walkFile);
    if (treeFile != nullptr)
        std::fclose(treeFile);
    if (pvFile != nullptr)
        std::fclose(pvFile);
    stats.print("datagen done");
    return 0;
}

// ---------------------------------------------------------------------------
// Rescore: replay recorded games and attach this engine's search scores
// ---------------------------------------------------------------------------
// Input: one game per line, "<result> <uci move> <uci move> ...", from the
// standard start position; result is 1-0, 0-1 or 1/2-1/2.

int run_rescore(const Options& o) {
    if (o.in.empty()) {
        std::fprintf(stderr, "datagen: rescore needs 'in <games.txt>'\n");
        return 1;
    }
    std::ifstream input(o.in);
    if (!input) {
        std::fprintf(stderr, "datagen: cannot open '%s'\n", o.in.c_str());
        return 1;
    }
    std::FILE* file = std::fopen(o.out.c_str(), "ab");
    if (file == nullptr) {
        std::fprintf(stderr, "datagen: cannot open '%s' for writing\n", o.out.c_str());
        return 1;
    }

    auto scratch = std::make_unique<thrawn::Position>();
    GameState game{pos, {}, 0};
    GameRecord record;
    Stats stats;
    stats.start = get_time_ms();

    std::printf("datagen rescore: %s nodes %llu/%llu skip %d plies -> %s\n", o.in.c_str(),
                static_cast<unsigned long long>(o.softNodes),
                static_cast<unsigned long long>(o.hardNodes), o.skipPlies, o.out.c_str());
    std::fflush(stdout);

    std::string line;
    while (!limit_reached(o, stats) && std::getline(input, line)) {
        std::istringstream tokens(line);
        std::string result;
        if (!(tokens >> result))
            continue;

        std::uint8_t wdl;
        if (result == "1-0") wdl = kWdlWhiteWin;
        else if (result == "0-1") wdl = kWdlBlackWin;
        else if (result == "1/2-1/2") wdl = kWdlDraw;
        else {
            ++stats.discarded;
            continue;
        }

        new_game();
        parse_fen(game.pos, start_position);
        game.ply = 0;
        game.reset_keys();

        bool recording = false;
        std::string moveText;
        while (tokens >> moveText) {
            const int move = uci_parse_move(game.pos, moveText.c_str());
            if (move == 0)
                break;   // not a legal move here: keep what was scored so far

            if (game.ply >= o.skipPlies) {
                if (!recording) {
                    record.begin(game.pos, game.ply);
                    recording = true;
                }
                const SearchOutcome search = run_search(game.pos, scratch.get(), o);
                stats.nodes += static_cast<std::uint64_t>(threadDatas[0].nodes);
                if (search.move == 0)
                    break;
                record.add(game.pos, move, search.score);
            }

            game.play(move);
        }

        if (!recording || record.positions == 0) {
            ++stats.discarded;
            continue;
        }

        const std::uint64_t gamePositions = record.positions;
        if (!record.write(file, wdl)) {
            std::fprintf(stderr, "datagen: write to '%s' failed\n", o.out.c_str());
            std::fclose(file);
            return 1;
        }
        stats.count(wdl, gamePositions);
        if (stats.games % static_cast<std::uint64_t>(o.reportEvery) == 0)
            stats.print("rescore");
    }

    std::fclose(file);
    stats.print("rescore done");
    return 0;
}

// ---------------------------------------------------------------------------
// Relabel: this engine's static evaluation for positions sampled elsewhere
// ---------------------------------------------------------------------------
// Input: a file of tree samples or PV lines, typically taken from the searches
// of another network. Every labelled position keeps its move and result and
// gets this engine's static evaluation as its score, so a network can be
// taught about the positions its own searches wander into.
//
// With `blend P` below 100 the new score is P% static evaluation and the rest
// the score in the file. For shallow search scores of this engine's own games
// that is a better label than either: at 400 nodes an even mix is a fifth
// closer to a deep search than the search score alone.

// The FEN of a 32-byte PackedBoard.
std::string unpack_fen(const std::uint8_t* packed) {
    std::uint64_t occupancy = 0;
    for (int i = 0; i < 8; ++i)
        occupancy |= static_cast<std::uint64_t>(packed[i]) << (8 * i);

    char board[64];
    std::fill(board, board + 64, ' ');
    std::string castling;
    int index = 0;
    bool rights[4] = {false, false, false, false};   // K Q k q
    for (std::uint64_t bb = occupancy; bb; bb &= bb - 1, ++index) {
        const int square = get_lsb_index(bb);   // a1 = 0
        const int code = (packed[8 + index / 2] >> ((index % 2) * 4)) & 0xF;
        const bool black = (code & 8) != 0;
        int type = code & 7;
        if (type == 6) {
            type = 3;
            if (square == 7) rights[0] = true;
            else if (square == 0) rights[1] = true;
            else if (square == 63) rights[2] = true;
            else if (square == 56) rights[3] = true;
        }
        const char letter = "pnbrqk"[type];
        board[square] = black ? letter : static_cast<char>(letter - 'a' + 'A');
    }

    std::string fen;
    for (int rank = 7; rank >= 0; --rank) {
        int empty = 0;
        for (int file = 0; file < 8; ++file) {
            const char piece = board[rank * 8 + file];
            if (piece == ' ') {
                ++empty;
                continue;
            }
            if (empty) fen += static_cast<char>('0' + empty);
            empty = 0;
            fen += piece;
        }
        if (empty) fen += static_cast<char>('0' + empty);
        if (rank) fen += '/';
    }

    fen += (packed[24] & 0x80) ? " b " : " w ";
    for (int i = 0; i < 4; ++i)
        if (rights[i]) castling += "KQkq"[i];
    fen += castling.empty() ? "-" : castling;

    const int ep = packed[24] & 0x7F;
    if (ep < 64) {
        fen += ' ';
        fen += static_cast<char>('a' + ep % 8);
        fen += static_cast<char>('1' + ep / 8);
    } else {
        fen += " -";
    }
    fen += ' ' + std::to_string(packed[25]);
    fen += ' ' + std::to_string(packed[26] | (packed[27] << 8));
    return fen;
}

int run_relabel(const Options& o) {
    if (o.in.empty()) {
        std::fprintf(stderr, "datagen: relabel needs 'in <samples.vf>'\n");
        return 1;
    }
    std::FILE* input = std::fopen(o.in.c_str(), "rb");
    if (input == nullptr) {
        std::fprintf(stderr, "datagen: cannot open '%s'\n", o.in.c_str());
        return 1;
    }
    std::FILE* file = std::fopen(o.out.c_str(), "ab");
    if (file == nullptr) {
        std::fprintf(stderr, "datagen: cannot open '%s' for writing\n", o.out.c_str());
        std::fclose(input);
        return 1;
    }

    const std::int64_t start = get_time_ms();
    std::uint64_t written = 0;
    std::uint64_t games = 0;
    std::uint64_t cut = 0;
    std::uint8_t header[32];
    std::vector<std::uint8_t> entries;
    std::vector<std::uint8_t> out;
    out.reserve(1 << 20);
    int moves[MAX_GENERATED_MOVES];
    bool ok = true;

    // A game is a 32-byte board, 4-byte entries (move, score) and a 4-byte
    // zero terminator.
    while (ok && std::fread(header, 1, 32, input) == 32) {
        entries.clear();
        std::uint8_t entry[4];
        bool terminated = false;
        while (std::fread(entry, 1, 4, input) == 4) {
            if ((entry[0] | entry[1] | entry[2] | entry[3]) == 0) {
                terminated = true;
                break;
            }
            entries.insert(entries.end(), entry, entry + 4);
        }
        if (!terminated)
            break;   // truncated file

        parse_fen(pos, unpack_fen(header).c_str());
        const std::size_t gameStart = out.size();
        out.insert(out.end(), header, header + 32);
        std::size_t kept = 0;
        for (std::size_t i = 0; i + 4 <= entries.size(); i += 4) {
            const std::uint16_t packedMove =
                static_cast<std::uint16_t>(entries[i] | (entries[i + 1] << 8));
            const int oldScore = static_cast<std::int16_t>(
                static_cast<std::uint16_t>(entries[i + 2] | (entries[i + 3] << 8)));

            const int count = legal_moves(pos, moves);
            int move = 0;
            for (int m = 0; m < count; ++m) {
                if (to_viri_move(moves[m]) == packedMove) {
                    move = moves[m];
                    break;
                }
            }
            if (move == 0) {
                ++cut;   // not a move of this position: keep what came before
                break;
            }

            // An entry marked as carrying no label stays that way, and a
            // position in check has no static evaluation to give.
            int whiteScore = oldScore;
            if (std::abs(oldScore) < kUnlabelled) {
                if (in_check(pos)) {
                    whiteScore = kUnlabelled;
                } else {
                    const int stmScore = evaluate(pos);
                    const int staticScore = pos->colour_to_move == white ? stmScore : -stmScore;
                    whiteScore = (o.blend * staticScore + (100 - o.blend) * oldScore) / 100;
                    ++written;
                }
            }
            put_u16(out, packedMove);
            put_u16(out, static_cast<std::uint16_t>(
                             static_cast<std::int16_t>(std::clamp(whiteScore, -32000, 32000))));
            ++kept;

            if (i + 8 <= entries.size())
                make_root_move(pos, move, all_moves);
        }
        if (kept == 0) {
            out.resize(gameStart);
            continue;
        }
        out.insert(out.end(), 4, 0);
        ++games;
        if (out.size() >= (1 << 20)) {
            ok = std::fwrite(out.data(), 1, out.size(), file) == out.size();
            out.clear();
        }
    }
    if (ok && !out.empty())
        ok = std::fwrite(out.data(), 1, out.size(), file) == out.size();
    std::fclose(input);
    ok = std::fclose(file) == 0 && ok;
    if (!ok) {
        std::fprintf(stderr, "datagen: write to '%s' failed\n", o.out.c_str());
        return 1;
    }

    const double seconds = std::max<std::int64_t>(1, get_time_ms() - start) / 1000.0;
    std::printf("relabel done games %llu positions %llu cut short %llu  %.0f pos/s  %.0f s\n",
                static_cast<unsigned long long>(games), static_cast<unsigned long long>(written),
                static_cast<unsigned long long>(cut), written / seconds, seconds);
    return 0;
}

} // namespace

int datagen_main(int argc, char** argv) {
    Options options;
    std::string error;
    if (!parse_options(argc, argv, options, error)) {
        std::fprintf(stderr, "datagen: %s\n", error.c_str());
        return 1;
    }

    tt->initTable(options.hashMb);
    search_silent = true;

    if (options.mode == "selfplay")
        return run_selfplay(options);
    if (options.mode == "rescore")
        return run_rescore(options);
    if (options.mode == "relabel")
        return run_relabel(options);

    std::fprintf(stderr, "datagen: unknown mode '%s' (selfplay | rescore | relabel)\n",
                 options.mode.c_str());
    return 1;
}
