#ifndef POSITION_H
#define POSITION_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
#include "constants.h"

namespace thrawn {

// Chimaera network dimensions the position state depends on. The rest of the
// architecture lives in nnue.cpp; the format contract is
// thrawn-nnue/docs/chimaera_spec.md.
constexpr int NNUE_ACC_SIZE = 1024;                  // accumulator width per perspective
constexpr int NNUE_HALF_SIZE = NNUE_ACC_SIZE / 2;    // pairwise output per perspective
constexpr int NNUE_KING_KEYS = 32;                   // (their queen, king bucket) x horizontal mirror
constexpr int NNUE_MAX_EXPERTS = 8;                  // output tails the pawn encoder can weigh
constexpr int NNUE_PK_CACHE_SIZE = 4096;             // pawn encoder cache entries
constexpr int NNUE_EVAL_CACHE_SIZE = 32768;          // evals kept per search thread
constexpr int NNUE_SIMD_ALIGNMENT = 64;

static_assert((NNUE_PK_CACHE_SIZE & (NNUE_PK_CACHE_SIZE - 1)) == 0, "cache size must be a power of two");
static_assert((NNUE_EVAL_CACHE_SIZE & (NNUE_EVAL_CACHE_SIZE - 1)) == 0, "cache size must be a power of two");

// Everything an accumulator encodes, independent of perspective: where the
// pieces are and which of them attack which. Accumulators are updated by
// diffing two of these, so any two positions with the same king bucket can be
// bridged - one ply apart, several plies apart, or a cached position from
// another branch.
struct NnueFeatures {
    // For the piece on each square, the pieces it attacks or defends that the
    // network has an input for. Zero for an empty square.
    alignas(NNUE_SIMD_ALIGNMENT) std::array<uint64_t, 64> targets;
    std::array<int8_t, 64> board;  // piece on each square, -1 when empty
    std::array<uint64_t, 12> pieces;
};

// Per-ply NNUE state. make_move only marks a ply as not computed; an
// accumulator is materialized when a node is actually evaluated, from the
// nearest computed ancestor or from the refresh cache.
struct alignas(NNUE_SIMD_ALIGNMENT) NnueState {
    // [perspective]: white's view, black's view.
    alignas(NNUE_SIMD_ALIGNMENT) std::array<std::array<int16_t, NNUE_ACC_SIZE>, 2> acc;
    NnueFeatures features;
    // Per perspective: the ply whose buffer holds this ply's accumulator - this
    // ply once computed, an ancestor when nothing changed for that perspective
    // (a null move) - or -1 while it has not been computed.
    std::array<int8_t, 2> acc_ply{{-1, -1}};
    // `features` describes this ply's position. Implied by acc_ply >= 0.
    bool features_ready = false;

    void invalidate() {
        acc_ply = {-1, -1};
        features_ready = false;
    }
};

// Accumulator refresh cache: one entry per perspective per king key. The
// piece-square block depends on the perspective's king only through its bucket
// and mirror, so that pair is an exact key. Each entry holds an accumulator and
// the features it was built from; a refresh diffs those against the live
// position and applies only the changes. `generation` ties the entry to the
// network it was built with (0 = never built).
struct alignas(NNUE_SIMD_ALIGNMENT) NnueRefreshEntry {
    alignas(NNUE_SIMD_ALIGNMENT) std::array<int16_t, NNUE_ACC_SIZE> acc;
    NnueFeatures features;
    uint32_t generation;
};

struct NnueRefreshCache {
    std::array<std::array<NnueRefreshEntry, NNUE_KING_KEYS>, 2> entries;  // [perspective][king key]
};

// Pawn encoder cache. The encoder's output depends only on the pawns, the
// perspective and which wing each king is on, so it is computed once per such
// configuration and reused. Entries are matched on the exact configuration,
// never on a hash alone.
struct alignas(NNUE_SIMD_ALIGNMENT) NnuePkEntry {
    alignas(NNUE_SIMD_ALIGNMENT) std::array<int16_t, NNUE_HALF_SIZE> embedding;
    // What these pawns add to each tail's gate when this perspective is the
    // side to move, and when it is the other side.
    std::array<std::array<int32_t, NNUE_MAX_EXPERTS>, 2> gates;
    uint64_t white_pawns;
    uint64_t black_pawns;
    uint32_t context;      // perspective, mirror and king zones
    uint32_t generation;   // 0 = empty
};

struct NnuePkCache {
    std::array<NnuePkEntry, NNUE_PK_CACHE_SIZE> entries;
    uint64_t probes;
    uint64_t misses;
};

// Evals of recently evaluated positions. The search asks for the same position
// again whenever the transposition table did not keep it, and the answer
// depends on nothing but the position, so a hit saves the whole evaluation.
// Upper 48 bits: position key (mixed with the network's generation), lower 16: eval.
struct NnueEvalCache {
    std::array<uint64_t, NNUE_EVAL_CACHE_SIZE> entries;

    uint64_t& entry(uint64_t positionKey) { return entries[positionKey & (NNUE_EVAL_CACHE_SIZE - 1)]; }
};

class NnueStack {
public:
    NnueStack();
    // Copies carry the accumulator stack but start with cold caches: both are
    // pure speed-ups (entries are exact for what they key on), so fresh ones
    // are always correct, and each search thread owns its own.
    NnueStack(const NnueStack& other);
    NnueStack& operator=(const NnueStack& other);
    NnueStack(NnueStack&& other) noexcept = default;
    NnueStack& operator=(NnueStack&& other) noexcept = default;

    NnueState& operator[](std::size_t index);
    const NnueState& operator[](std::size_t index) const;

    void copy_up_to(const NnueStack& other, int ply);

    NnueRefreshCache& refresh_cache() { return *cache; }
    // Allocated on first use: scratch positions that never evaluate do not pay
    // for it.
    NnuePkCache& pk_cache();
    const NnuePkCache* pk_cache_if_allocated() const { return pawn_king.get(); }
    NnueEvalCache& eval_cache();

private:
    std::unique_ptr<std::array<NnueState, MAX_DEPTH + 1>> states;
    std::unique_ptr<NnueRefreshCache> cache;
    std::unique_ptr<NnuePkCache> pawn_king;
    std::unique_ptr<NnueEvalCache> evals;
};

// Zobrist keys of slices of the position, kept up to date by make_move. They
// index the tables that carry what was learned in one position over to every
// other one sharing the slice.
struct StructureKeys {
    enum Slice { Pawns, Minors, WhitePieces, BlackPieces, SliceCount };  // Minors: knights, bishops and kings

    std::array<uint64_t, SliceCount> keys{};

    uint64_t operator[](int slice) const { return keys[static_cast<std::size_t>(slice)]; }
    bool operator==(const StructureKeys& other) const { return keys == other.keys; }

    // Adds or removes the key of one piece on one square, or both at once for
    // a piece that moves.
    void toggle(int piece, uint64_t key) {
        const std::array<uint64_t, SliceCount>& member = kMember[static_cast<std::size_t>(piece)];
        for (std::size_t slice = 0; slice < SliceCount; ++slice)
            keys[slice] ^= key & member[slice];
    }

private:
    // [piece][slice]: all ones where the piece belongs to the slice.
    static constexpr uint64_t kYes = ~0ULL;
    static constexpr std::array<std::array<uint64_t, SliceCount>, 12> kMember = {{
        {kYes, 0, 0, 0},  // P
        {0, kYes, kYes, 0}, {0, kYes, kYes, 0}, {0, 0, kYes, 0}, {0, 0, kYes, 0}, {0, kYes, kYes, 0},  // N B R Q K
        {kYes, 0, 0, 0},  // p
        {0, kYes, 0, kYes}, {0, kYes, 0, kYes}, {0, 0, 0, kYes}, {0, 0, 0, kYes}, {0, kYes, 0, kYes},  // n b r q k
    }};
};

// Holds the irreversible state and capture delta needed to unmake one move.
struct UndoData {
    int move = 0;
    int captured_piece = -1;
    int captured_square = null_sq;
    int castle_rights = 0;
    int enpassant = null_sq;
    int fifty_move = 0;
    uint64_t zobristKey = 0ULL;
    StructureKeys structure;
};

class Position {
public:
    //============= CURRENT BOARD STATE =============//

    std::array<uint64_t, 12> piece_bitboards;
    std::array<uint64_t, 3>  occupancies;
    int colour_to_move;
    int enpassant;
    int castle_rights;
    uint64_t zobristKey;
    StructureKeys structure;
    int fifty_move;

    // Piece-on-square lookup (mailbox) kept in sync with piece_bitboards.
    // Holds the piece index (P..k) on each square, or -1 when empty. Lets the
    // make-move hot path resolve a captured piece with one load instead of a
    // branchy linear scan over the 12 piece bitboards. Placed next to the board
    // state so the make/unmake working set stays cache-line local.
    std::array<int8_t, 64> mailbox;

    std::array<uint64_t, 1028> repetition_table; 
    int repetition_index;

    int ply;
    NnueStack nnue_stack;

    //============= ATTACK AND HASHING TABLES =============//

    static std::array<std::array<uint64_t, 64>, 2> pawn_attacks;
    static std::array<uint64_t, 64> knight_attacks;
    static std::array<uint64_t, 64> king_attacks;

    static std::array<uint64_t, 64> bishop_masks;
    static std::array<uint64_t, 64> rook_masks;

#if defined(USE_PEXT)
    // PEXT path: each square owns exactly 2^relevant_bits slots in a flat table
    // addressed via *_attack_offset[square]; index = pext(occupancy, mask).
    // Shrinks rook 2MB->~800KB and bishop 256KB->~41KB (better L2/L3 residency
    // on x86, where this matters more than on M4's 4MB L2).
    static constexpr int BISHOP_TABLE_SIZE = 5248;
    static constexpr int ROOK_TABLE_SIZE = 102400;
    static std::array<int, 64> bishop_attack_offset;
    static std::array<int, 64> rook_attack_offset;
    static std::array<uint64_t, BISHOP_TABLE_SIZE> bishop_attacks;
    static std::array<uint64_t, ROOK_TABLE_SIZE> rook_attacks;
#else
    static std::array<std::array<uint64_t, 512>, 64> bishop_attacks;
    static std::array<std::array<uint64_t, 4096>, 64> rook_attacks;
#endif

    // For two squares on a common rank, file or diagonal: between_bb holds the
    // squares strictly between them, line_bb the whole board line through both
    // (endpoints included). Both are 0 for squares that are not aligned.
    static std::array<std::array<uint64_t, 64>, 64> between_bb;
    static std::array<std::array<uint64_t, 64>, 64> line_bb;

    static uint64_t piece_hashkey[12][64];
    static uint64_t enpassant_hashkey[64];
    static uint64_t castling_hashkey[16];
    static uint64_t colour_to_move_hashkey;

    //============= UNDO STACK =============//
    UndoData undo_stack[MAX_DEPTH + 1];

    //============= CONSTRUCTORS & METHODS =============//
    Position();
    Position(const Position& other);
    Position& operator=(const Position& other);
};

} // namespace thrawn

#endif
