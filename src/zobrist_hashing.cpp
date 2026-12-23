#include "zobrist_hashing.h"
#include "bitboard.h"
#include "bitboard_helpers.h"

namespace {

// SplitMix64. The keys must be linearly independent over XOR, or distinct
// positions share a key far more often than 64 bits suggest: a xorshift
// generator with 32 bits of state, being linear itself, only ever yields keys
// from a 32-dimensional space, however many bits of its output are joined.
uint64_t next_hashkey(uint64_t& state)
{
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t value = state;
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBULL;
    return value ^ (value >> 31);
}

} // namespace

void init_hashkeys(thrawn::Position* pos)
{
    uint64_t state = 0;
    // piece hashkey
    for (int piece = P; piece<=k; piece++)
    {
        for (int sq = 0; sq<64; sq++)
        {
            pos->piece_hashkey[piece][sq] = next_hashkey(state);
        }
    }

    // enpassant hashkey
    for (int sq=0;sq<64;sq++)
    {
        pos->enpassant_hashkey[sq] = next_hashkey(state);
    }

    // castling hashkey
    for (int i=0;i<16;i++)
    {
        pos->castling_hashkey[i] = next_hashkey(state);
    }

    pos->colour_to_move_hashkey = next_hashkey(state);
}

thrawn::StructureKeys gen_structure_keys(const thrawn::Position* pos)
{
    thrawn::StructureKeys structure;
    for (int piece = P; piece <= k; piece++)
    {
        uint64_t bitboard = pos->piece_bitboards[piece];
        while (bitboard)
            structure.toggle(piece, pos->piece_hashkey[piece][pop_lsb(bitboard)]);
    }
    return structure;
}

uint64_t gen_hashkey(thrawn::Position* pos)
{
    uint64_t hashkey = 0ULL;
    uint64_t bitboard;

    for (int piece=P;piece<=k;piece++)
    {
        bitboard = pos->piece_bitboards[piece];
        while(bitboard)
        {
            int sq = pop_lsb(bitboard);
            hashkey ^= pos->piece_hashkey[piece][sq];

        }
    }

    if (pos->enpassant!=null_sq)
        hashkey ^= pos->enpassant_hashkey[pos->enpassant];
    
    hashkey ^= pos->castling_hashkey[pos->castle_rights];

    if (pos->colour_to_move == black)
        hashkey ^= pos->colour_to_move_hashkey;
    
    return hashkey;
}
