#include "nnue.h"

#include "bitboard.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <vector>

#if defined(USE_AVX2) || defined(USE_AVX512)
#include <immintrin.h>
#define CHIMAERA_SIMD 1
#elif defined(USE_NEON)
#include <arm_neon.h>
#define CHIMAERA_SIMD 1
#endif

// Default network, embedded in the binary at build time (nnue_embedded_data.S)
// so the engine runs standalone. An explicit EvalFile takes priority when it
// loads (see nnue_init).
extern "C" const unsigned char g_embedded_nnue_data[];
extern "C" const unsigned char g_embedded_nnue_end[];
// Display name of the embedded network (NNUE_FILE's basename), stored in the
// same object as the weights.
extern "C" const char g_embedded_nnue_name[];

namespace {

using thrawn::NnueFeatures;
using thrawn::NnuePkCache;
using thrawn::NnuePkEntry;
using thrawn::NnueRefreshEntry;
using thrawn::NnueState;

// ---------------------------------------------------------------------------
// Architecture
//
//   per perspective:
//     accumulator (768) = bias + piece-square rows (768 wide)
//                              + tension rows (384 wide, into the first half)
//     gate        (384) = pawn encoder: 101 -> 64 (SCReLU) -> 384, cached
//     x[i]              = crelu(acc[i]) * crelu(acc[i + 384] + gate[i])
//
//   so each pairwise product has one factor shaped by piece tension and one
//   shaped by pawn structure.
//   [x(side to move), x(other side)] (768) -> 16 -> [crelu, square] (32)
//                                          -> 32 (crelu) -> 1, per output bucket
// ---------------------------------------------------------------------------

constexpr int kAcc = thrawn::NNUE_ACC_SIZE;
constexpr int kHalf = thrawn::NNUE_HALF_SIZE;
constexpr int kAlign = thrawn::NNUE_SIMD_ALIGNMENT;

// Piece-square block: king bucket x (own P N B R Q K, their P N B R Q K) x square.
constexpr int kKingBuckets = 8;
constexpr int kKpsPlane = 12 * 64;
constexpr int kKpsInputs = kKingBuckets * kKpsPlane;

// Tension block: flag x (own P N B R Q, their P N B R Q) x square.
constexpr int kTenLesser = 0;
constexpr int kTenHanging = 1;
constexpr int kTenPinned = 2;
constexpr int kTenFlags = thrawn::NNUE_TENSION_PLANES;
constexpr int kTenPlane = 10 * 64;
constexpr int kTenInputs = kTenFlags * kTenPlane;
constexpr int kTenWidth = kHalf;  // tension rows cover accumulator elements [0, kTenWidth)

// Pawn encoder inputs: own pawns, their pawns, and the wing each king is on.
// Kings enter only as coarse zones, so the encoder's input changes rarely in a
// search tree and its output can be cached per pawn structure.
constexpr int kPkOwnPawn = 0;
constexpr int kPkTheirPawn = 48;
constexpr int kPkOwnZone = 96;    // own king (on files e..h after mirroring): e-f, g-h
constexpr int kPkTheirZone = 98;  // their king, same frame: files a-c, d-e, f-h
constexpr int kPkInputs = 101;
constexpr int kPkHidden = 64;
constexpr int kPkChunks = kPkHidden / 4;  // the output layer consumes four hidden units at a time
constexpr std::array<int, 8> kPkTheirZoneOfFile = {0, 0, 0, 1, 1, 2, 2, 2};

constexpr int kL1 = 16;
constexpr int kL2In = 2 * kL1;
constexpr int kL2 = 32;
constexpr int kOutputBuckets = 8;
constexpr int kL1Chunks = kAcc / 4;  // L1 consumes its input four bytes at a time

// Integer arithmetic (see the spec's "Integer inference" section).
constexpr int kActOne = 255;          // accumulator / encoder hidden "1.0"
constexpr int kPkSquareShift = 9;     // encoder SCReLU: h * h >> 9 -> 0..127
constexpr int kPkOutShift = 5;        // encoder output back to accumulator scale
constexpr int kPairShift = 9;         // pairwise product -> 0..127
constexpr int kL1Clamp = 8128;        // L1 "1.0"
constexpr int kL1CreluShift = 3;      // -> 0..1016
constexpr int kL1SquareShift = 16;    // -> 0..1008
constexpr int kL2ActMax = 1016;       // largest L2 input / L3 input
constexpr int kL2Shift = 12;
constexpr int32_t kL2Clamp = kL2ActMax << kL2Shift;
constexpr int64_t kOutOne = 4161600;  // cp = out * eval_scale / kOutOne
constexpr int kMaxEval = 30000;       // well inside the mate-score range

static_assert(kAcc == 2 * kHalf && kHalf % 64 == 0, "pairwise kernels consume 64 lanes per step");
static_assert(kL1 == 16 && kL2 == 32, "L1/L2 kernels are written for 16 and 32 outputs");
static_assert(kPkHidden % 4 == 0 && kHalf % 64 == 0, "encoder output kernel works on 4 inputs x 64 outputs");

// King bucket by oriented king square (own back rank first, files e..h): the
// four back-rank squares each get a bucket, the second rank two, ranks 3-4 one,
// and everything beyond shares the last.
constexpr std::array<int, 32> kKingBucket = {
    0, 1, 2, 3,
    4, 4, 5, 5,
    6, 6, 6, 6,
    6, 6, 6, 6,
    7, 7, 7, 7,
    7, 7, 7, 7,
    7, 7, 7, 7,
    7, 7, 7, 7,
};

constexpr uint64_t kFileA = 0x0101010101010101ULL;
constexpr uint64_t kFileH = kFileA << 7;
constexpr uint64_t kPawnRanks = 0x00FFFFFFFFFFFF00ULL;

// ---------------------------------------------------------------------------
// Network
// ---------------------------------------------------------------------------

constexpr char kMagic[8] = {'C', 'H', 'I', 'M', 'A', 'E', 'R', 'A'};
constexpr uint32_t kVersion = 1;
constexpr std::size_t kHeaderSize = 64;
constexpr std::size_t kNameSize = 24;
constexpr const char* kEmbeddedEvalFile = "<embedded>";

struct AlignedDelete {
    void operator()(unsigned char* p) const { ::operator delete[](p, std::align_val_t{kAlign}); }
};
using AlignedBytes = std::unique_ptr<unsigned char[], AlignedDelete>;

AlignedBytes allocate_aligned(std::size_t size) {
    return AlignedBytes(static_cast<unsigned char*>(::operator new[](size, std::align_val_t{kAlign})));
}

struct Network {
    // The large tables are used in place, in file order. Every tensor starts
    // on a 64-byte boundary of the file, and the file is held 64-byte aligned.
    const int16_t* kps = nullptr;       // [kKpsInputs][kAcc]
    const int16_t* acc_bias = nullptr;  // [kAcc]
    const int16_t* ten = nullptr;       // [kTenInputs][kTenWidth]
    const int16_t* pk1w = nullptr;      // [kPkInputs][kPkHidden]
    const int16_t* pk1b = nullptr;      // [kPkHidden]
    const int32_t* pk2b = nullptr;      // [kHalf]
    // A block whose output weights are all zero contributes nothing, and the
    // evaluation then skips the work that would feed it.
    bool has_tension = true;
    bool has_gate = true;

    // The small layers are re-laid for the kernels, per output bucket where
    // the layer has buckets:
    //   pk2w[chunk][output * 4 + t]         weight of hidden unit 4 * chunk + t
    //   l1w[bucket][chunk][output * 4 + t]  weight of input 4 * chunk + t
    //   l2w[bucket][pair][output * 2 + t]   weight of input 2 * pair + t
    alignas(kAlign) int8_t pk2w[kPkChunks][kHalf * 4];
    alignas(kAlign) int8_t l1w[kOutputBuckets][kL1Chunks][kL1 * 4];
    alignas(kAlign) int32_t l1b[kOutputBuckets][kL1];
    alignas(kAlign) int16_t l2w[kOutputBuckets][kL2In / 2][kL2 * 2];
    alignas(kAlign) int32_t l2b[kOutputBuckets][kL2];
    alignas(kAlign) int16_t l3w[kOutputBuckets][kL2];
    int32_t l3b[kOutputBuckets];

    int32_t eval_scale = 0;
    // Unique per loaded network; cache entries carry it so one built for
    // another network is never reused. Never 0.
    uint32_t generation = 0;
    std::string name;
    std::string source;
    AlignedBytes storage;  // empty when the tables alias the embedded network
};

std::mutex g_network_mutex;
std::shared_ptr<const Network> g_network_owner;
std::atomic<const Network*> g_network_raw{nullptr};
std::atomic<uint32_t> g_next_generation{1};

const Network* current_network() {
    return g_network_raw.load(std::memory_order_acquire);
}

bool host_is_little_endian() {
    const uint16_t probe = 0x0102;
    unsigned char first;
    std::memcpy(&first, &probe, 1);
    return first == 0x02;
}

uint32_t read_u32(const unsigned char* p) {
    uint32_t value;
    std::memcpy(&value, p, sizeof(value));
    return value;
}

template <typename T>
int64_t magnitude(T value) {
    return value < 0 ? -static_cast<int64_t>(value) : static_cast<int64_t>(value);
}

// Builds a Network over `data`, which must be 64-byte aligned and outlive it.
bool parse_network(const unsigned char* data, std::size_t size, Network& net, std::string& error) {
    if (!host_is_little_endian()) {
        error = "big-endian hosts are not supported";
        return false;
    }
    if (size < kHeaderSize || std::memcmp(data, kMagic, sizeof(kMagic)) != 0) {
        error = "not a Chimaera network (bad magic)";
        return false;
    }

    const uint32_t expected[7] = {kVersion, kAcc, kKingBuckets, kPkHidden, kL1, kL2, kOutputBuckets};
    static const char* const field[7] = {"version", "accumulator", "king buckets", "encoder hidden",
                                         "l1", "l2", "output buckets"};
    for (int i = 0; i < 7; ++i) {
        const uint32_t found = read_u32(data + 8 + 4 * i);
        if (found != expected[i]) {
            error = std::string("header mismatch: ") + field[i] + " is " + std::to_string(found) +
                    ", this build expects " + std::to_string(expected[i]);
            return false;
        }
    }
    net.eval_scale = static_cast<int32_t>(read_u32(data + 36));
    if (net.eval_scale <= 0 || net.eval_scale > 100000) {
        error = "invalid eval scale " + std::to_string(net.eval_scale);
        return false;
    }
    const char* name = reinterpret_cast<const char*>(data + 40);
    net.name.assign(name, strnlen(name, kNameSize));

    std::size_t at = kHeaderSize;
    bool truncated = false;
    auto take = [&](std::size_t bytes) -> const unsigned char* {
        const unsigned char* p = data + at;
        if (bytes > size - std::min(at, size))
            truncated = true;
        at += bytes;
        return p;
    };
    auto take_i16 = [&](std::size_t n) { return reinterpret_cast<const int16_t*>(take(n * sizeof(int16_t))); };
    auto take_i32 = [&](std::size_t n) { return reinterpret_cast<const int32_t*>(take(n * sizeof(int32_t))); };

    net.kps = take_i16(static_cast<std::size_t>(kKpsInputs) * kAcc);
    net.acc_bias = take_i16(kAcc);
    net.ten = take_i16(static_cast<std::size_t>(kTenInputs) * kTenWidth);
    net.has_tension = std::any_of(net.ten, net.ten + static_cast<std::size_t>(kTenInputs) * kTenWidth,
                                  [](int16_t w) { return w != 0; });
    net.pk1w = take_i16(kPkInputs * kPkHidden);
    net.pk1b = take_i16(kPkHidden);
    const int8_t* pk2w = reinterpret_cast<const int8_t*>(take(kPkHidden * kHalf));           // [hidden][output]
    net.pk2b = take_i32(kHalf);
    net.has_gate = std::any_of(pk2w, pk2w + kPkHidden * kHalf, [](int8_t w) { return w != 0; }) ||
                   std::any_of(net.pk2b, net.pk2b + kHalf, [](int32_t b) { return b != 0; });
    const int8_t* l1w = reinterpret_cast<const int8_t*>(take(kAcc * kOutputBuckets * kL1));  // [input][bucket][output]
    const int32_t* l1b = take_i32(kOutputBuckets * kL1);
    const int16_t* l2w = take_i16(kL2In * kOutputBuckets * kL2);                             // [input][bucket][output]
    const int32_t* l2b = take_i32(kOutputBuckets * kL2);
    const int16_t* l3w = take_i16(kL2 * kOutputBuckets);                                     // [input][bucket]
    const int32_t* l3b = take_i32(kOutputBuckets);
    if (truncated) {
        error = "file too short: need " + std::to_string(at) + " bytes, have " + std::to_string(size);
        return false;
    }

    for (int j = 0; j < kPkHidden; ++j)
        for (int o = 0; o < kHalf; ++o)
            net.pk2w[j / 4][o * 4 + j % 4] = pk2w[j * kHalf + o];
    for (int b = 0; b < kOutputBuckets; ++b) {
        for (int i = 0; i < kAcc; ++i)
            for (int o = 0; o < kL1; ++o)
                net.l1w[b][i / 4][o * 4 + i % 4] = l1w[(i * kOutputBuckets + b) * kL1 + o];
        for (int i = 0; i < kL2In; ++i)
            for (int o = 0; o < kL2; ++o)
                net.l2w[b][i / 2][o * 2 + i % 2] = l2w[(i * kOutputBuckets + b) * kL2 + o];
        for (int o = 0; o < kL2; ++o)
            net.l3w[b][o] = l3w[o * kOutputBuckets + b];
        std::memcpy(net.l1b[b], l1b + b * kL1, sizeof(net.l1b[b]));
        std::memcpy(net.l2b[b], l2b + b * kL2, sizeof(net.l2b[b]));
        net.l3b[b] = l3b[b];
    }

    // The inference code accumulates in int32 without overflow checks. Reject
    // any network whose weights could overflow it for some input, so the
    // arithmetic is exact for every network that loads.
    constexpr int64_t kLimit = INT32_MAX;
    constexpr int64_t kPkActMax = (kActOne * kActOne) >> kPkSquareShift;
    for (int i = 0; i < kHalf; ++i) {
        int64_t sum = 0;
        for (int j = 0; j < kPkHidden; ++j)
            sum += magnitude(pk2w[j * kHalf + i]);
        if (magnitude(net.pk2b[i]) + kPkActMax * sum + (1 << (kPkOutShift - 1)) > kLimit) {
            error = "encoder output weights can overflow int32";
            return false;
        }
    }
    for (int b = 0; b < kOutputBuckets; ++b) {
        for (int o = 0; o < kL1; ++o) {
            int64_t sum = 0;
            for (int c = 0; c < kL1Chunks; ++c)
                for (int t = 0; t < 4; ++t)
                    sum += magnitude(net.l1w[b][c][o * 4 + t]);
            if (magnitude(net.l1b[b][o]) + 127 * sum > kLimit) {
                error = "l1 weights can overflow int32";
                return false;
            }
        }
        int64_t l3_sum = 0;
        for (int o = 0; o < kL2; ++o) {
            int64_t sum = 0;
            for (int p = 0; p < kL2In / 2; ++p)
                sum += magnitude(net.l2w[b][p][o * 2]) + magnitude(net.l2w[b][p][o * 2 + 1]);
            if (magnitude(net.l2b[b][o]) + kL2ActMax * sum > kLimit) {
                error = "l2 weights can overflow int32";
                return false;
            }
            l3_sum += magnitude(net.l3w[b][o]);
        }
        if (magnitude(net.l3b[b]) + kL2ActMax * l3_sum > kLimit) {
            error = "l3 weights can overflow int32";
            return false;
        }
    }
    return true;
}

std::unique_ptr<Network> load_network_from_file(const std::string& path, std::string& error) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        error = "could not open file";
        return nullptr;
    }
    const std::streamoff size = stream.tellg();
    if (size < static_cast<std::streamoff>(kHeaderSize) || size > (std::streamoff{1} << 30)) {
        error = "not a Chimaera network (unexpected size)";
        return nullptr;
    }
    auto net = std::make_unique<Network>();
    net->storage = allocate_aligned(static_cast<std::size_t>(size));
    stream.seekg(0);
    stream.read(reinterpret_cast<char*>(net->storage.get()), size);
    if (!stream) {
        error = "could not read file";
        return nullptr;
    }
    if (!parse_network(net->storage.get(), static_cast<std::size_t>(size), *net, error))
        return nullptr;
    net->source = path;
    return net;
}

std::unique_ptr<Network> load_embedded_network(std::string& error) {
    const std::size_t size = static_cast<std::size_t>(g_embedded_nnue_end - g_embedded_nnue_data);
    auto net = std::make_unique<Network>();
    const unsigned char* data = g_embedded_nnue_data;
    // nnue_embedded_data.S aligns the blob, so it is normally used in place;
    // the copy only covers a toolchain that ignored the alignment request.
    if (reinterpret_cast<std::uintptr_t>(data) % kAlign != 0) {
        net->storage = allocate_aligned(size);
        std::memcpy(net->storage.get(), data, size);
        data = net->storage.get();
    }
    if (!parse_network(data, size, *net, error))
        return nullptr;
    net->source = g_embedded_nnue_name;
    return net;
}

void activate_network(std::unique_ptr<Network> loaded) {
    loaded->generation = g_next_generation.fetch_add(1, std::memory_order_relaxed);
    std::shared_ptr<const Network> network(std::move(loaded));
    std::lock_guard<std::mutex> lock(g_network_mutex);
    g_network_raw.store(network.get(), std::memory_order_release);
    g_network_owner = std::move(network);
}

std::string trim_copy(const std::string& value) {
    std::size_t start = 0;
    while (start < value.size() && std::isspace(static_cast<unsigned char>(value[start])))
        ++start;
    std::size_t end = value.size();
    while (end > start && std::isspace(static_cast<unsigned char>(value[end - 1])))
        --end;
    return value.substr(start, end - start);
}

bool looks_like_absolute_path(const std::string& path) {
#ifdef _WIN32
    return path.size() > 2 && std::isalpha(static_cast<unsigned char>(path[0])) && path[1] == ':';
#else
    return !path.empty() && path[0] == '/';
#endif
}

std::vector<std::string> candidate_paths(const std::string& path) {
    std::vector<std::string> candidates{path};
    if (!looks_like_absolute_path(path) && path.rfind("./", 0) != 0 && path.rfind("../", 0) != 0)
        candidates.push_back("src/" + path);
    return candidates;
}

// ---------------------------------------------------------------------------
// Features
// ---------------------------------------------------------------------------

// Asks for every cache line of [address, address + bytes).
inline void prefetch_bytes(const void* address, std::size_t bytes) {
#if defined(__GNUC__) || defined(__clang__)
    const char* p = static_cast<const char*>(address);
    for (std::size_t offset = 0; offset < bytes; offset += 64)
        __builtin_prefetch(p + offset, 0, 3);
#else
    (void)address;
    (void)bytes;
#endif
}

inline int lsb(uint64_t bb) {
    return get_lsb_index(bb);
}

inline int king_square(const NnueFeatures& f, int colour) {
    return lsb(f.pieces[colour == white ? K : k]);
}

inline uint64_t colour_pieces(const NnueFeatures& f, int colour) {
    const int o = colour == white ? 0 : 6;
    return f.pieces[P + o] | f.pieces[N + o] | f.pieces[B + o] | f.pieces[R + o] | f.pieces[Q + o] | f.pieces[K + o];
}

// How one side looks at the board: flipped vertically so its own back rank
// comes first, mirrored horizontally so its own king stands on files e..h.
struct View {
    int orient;    // XOR taking an engine square (a8 = 0) to the oriented square (own a1 = 0)
    int bucket;    // king bucket of the piece-square block
    int key;       // bucket * 2 + mirrored: the refresh-cache slot
    int own_zone;  // pawn encoder: 0 with the (mirrored) own king on files e-f, 1 on g-h
    bool mirrored;
};

inline View make_view(int perspective, int king) {
    View view;
    view.mirrored = (king & 7) < 4;
    view.orient = (perspective == white ? 56 : 0) ^ (view.mirrored ? 7 : 0);
    const int oriented = king ^ view.orient;
    // Oriented king square folded onto files e..h: rank * 4 + file - 4.
    view.bucket = kKingBucket[static_cast<std::size_t>((oriented >> 3) * 4 + (oriented & 7) - 4)];
    view.key = view.bucket * 2 + (view.mirrored ? 1 : 0);
    view.own_zone = ((oriented & 7) - 4) / 2;
    return view;
}

inline int their_zone(const View& view, int their_king) {
    return kPkTheirZoneOfFile[static_cast<std::size_t>((their_king ^ view.orient) & 7)];
}

// Squares attacked by one colour, split by attacker class. Sliders stop at the
// first piece of either colour; there is no x-ray.
struct AttackSet {
    uint64_t pawn = 0;
    uint64_t minor = 0;
    uint64_t rook = 0;
    uint64_t all = 0;
};

AttackSet attack_set(const thrawn::Position* pos, const NnueFeatures& f, int colour, uint64_t occ) {
    const int o = colour == white ? 0 : 6;
    AttackSet set;

    const uint64_t pawns = f.pieces[P + o];
    set.pawn = colour == white ? ((pawns & ~kFileA) >> 9) | ((pawns & ~kFileH) >> 7)
                               : ((pawns & ~kFileA) << 7) | ((pawns & ~kFileH) << 9);
    for (uint64_t bb = f.pieces[N + o]; bb; bb &= bb - 1)
        set.minor |= pos->knight_attacks[lsb(bb)];
    for (uint64_t bb = f.pieces[B + o]; bb; bb &= bb - 1)
        set.minor |= get_bishop_attacks(pos, lsb(bb), occ);
    for (uint64_t bb = f.pieces[R + o]; bb; bb &= bb - 1)
        set.rook |= get_rook_attacks(pos, lsb(bb), occ);

    uint64_t rest = pos->king_attacks[lsb(f.pieces[K + o])];
    for (uint64_t bb = f.pieces[Q + o]; bb; bb &= bb - 1)
        rest |= get_queen_attacks(pos, lsb(bb), occ);

    set.all = set.pawn | set.minor | set.rook | rest;
    return set;
}

// Pieces of `colour` that are the only piece between their own king and an
// enemy slider aimed at it.
uint64_t pinned_pieces(const thrawn::Position* pos, const NnueFeatures& f, int colour, uint64_t own, uint64_t occ) {
    const int o = colour == white ? 0 : 6;
    const int t = 6 - o;
    const int king = lsb(f.pieces[K + o]);

    uint64_t snipers = (get_rook_attacks(pos, king, 0) & (f.pieces[R + t] | f.pieces[Q + t])) |
                       (get_bishop_attacks(pos, king, 0) & (f.pieces[B + t] | f.pieces[Q + t]));
    uint64_t result = 0;
    for (; snipers; snipers &= snipers - 1) {
        const uint64_t between = pos->between_bb[king][lsb(snipers)] & occ;
        if (between != 0 && (between & (between - 1)) == 0)
            result |= between & own;
    }
    return result;
}

// Piece placement plus the three tension planes, each over both colours'
// non-king pieces:
//   lesser   attacked by an enemy piece of a cheaper class (pawn < minor < rook < queen)
//   hanging  attacked by any enemy piece, defended by none, and not `lesser`
//   pinned   absolutely pinned to its own king
// Requires both kings on the board.
// `with_tension == false` leaves the tension planes empty, for a network that
// has no tension block.
NnueFeatures compute_features(const thrawn::Position* pos, bool with_tension = true) {
    NnueFeatures f;
    f.pieces = pos->piece_bitboards;
    f.board = pos->mailbox;
    f.tension = {0, 0, 0};
    if (!with_tension)
        return f;

    const uint64_t side[2] = {colour_pieces(f, white), colour_pieces(f, black)};
    const uint64_t occ = side[white] | side[black];
    const AttackSet attacks[2] = {attack_set(pos, f, white, occ), attack_set(pos, f, black, occ)};

    for (int colour = white; colour <= black; ++colour) {
        const int o = colour == white ? 0 : 6;
        const AttackSet& enemy = attacks[colour ^ 1];
        const uint64_t minors = f.pieces[N + o] | f.pieces[B + o];
        const uint64_t rooks = f.pieces[R + o];
        const uint64_t queens = f.pieces[Q + o];

        const uint64_t lesser = ((minors | rooks | queens) & enemy.pawn) |
                                ((rooks | queens) & enemy.minor) |
                                (queens & enemy.rook);
        const uint64_t non_king = side[colour] & ~f.pieces[K + o];

        f.tension[kTenLesser] |= lesser;
        f.tension[kTenHanging] |= non_king & enemy.all & ~attacks[colour].all & ~lesser;
        f.tension[kTenPinned] |= pinned_pieces(pos, f, colour, side[colour], occ);
    }
    return f;
}

inline int output_bucket(const NnueFeatures& f) {
    const int men = count_bits(colour_pieces(f, white) | colour_pieces(f, black));
    return std::clamp((men - 2) / 4, 0, kOutputBuckets - 1);
}

// Calls kps/ten/pk once per active input of `perspective`, with the input's
// index inside its block. This is the definition of the feature set; the
// incremental path below reaches the same rows by diffing instead.
template <typename Kps, typename Ten, typename Pk>
void for_each_feature(const NnueFeatures& f, int perspective, Kps&& kps, Ten&& ten, Pk&& pk) {
    const View view = make_view(perspective, king_square(f, perspective));

    for (int piece = P; piece <= k; ++piece) {
        const int rel = (piece / 6) != perspective;
        const int type = piece % 6;
        const int plane = view.bucket * kKpsPlane + (rel * 6 + type) * 64;
        for (uint64_t bb = f.pieces[piece]; bb; bb &= bb - 1)
            kps(plane + (lsb(bb) ^ view.orient));
        if (type == K)
            continue;
        for (int flag = 0; flag < kTenFlags; ++flag) {
            const int ten_plane = flag * kTenPlane + (rel * 5 + type) * 64;
            for (uint64_t bb = f.pieces[piece] & f.tension[flag]; bb; bb &= bb - 1)
                ten(ten_plane + (lsb(bb) ^ view.orient));
        }
    }

    const int own = perspective == white ? 0 : 6;
    const int their = 6 - own;
    for (uint64_t bb = f.pieces[P + own] & kPawnRanks; bb; bb &= bb - 1)
        pk(kPkOwnPawn + (lsb(bb) ^ view.orient) - 8);
    for (uint64_t bb = f.pieces[P + their] & kPawnRanks; bb; bb &= bb - 1)
        pk(kPkTheirPawn + (lsb(bb) ^ view.orient) - 8);
    pk(kPkOwnZone + view.own_zone);
    pk(kPkTheirZone + their_zone(view, lsb(f.pieces[K + their])));
}

// ---------------------------------------------------------------------------
// Accumulator kernel: dst = src + added rows - removed rows, int16, wrapping
// ---------------------------------------------------------------------------

template <int Capacity>
struct RowList {
    const int16_t* rows[Capacity + 1];  // one spare slot: push_if always writes
    int count = 0;
    // Branch-free conditional append: which rows change is data the branch
    // predictor cannot learn.
    void push_if(const int16_t* row, bool wanted) {
        rows[count] = row;
        count += wanted;
    }
};

// Rows to add and remove. One piece per square bounds the piece-square lists
// at 64 rows and the tension lists at 3 * 64.
struct Changes {
    RowList<64> kps_add, kps_sub;
    RowList<kTenFlags * 64> ten_add, ten_sub;

    // In units of half an accumulator pass: a tension row is half as wide.
    int cost() const { return 2 * (kps_add.count + kps_sub.count) + ten_add.count + ten_sub.count; }
    void clear() { kps_add.count = kps_sub.count = ten_add.count = ten_sub.count = 0; }
};

// Registers per accumulator tile: as many as `most` allows while tiles still
// divide the tension width (and with it the accumulator).
constexpr int tile_registers(int lanes, int most) {
    for (int regs = most; regs > 1; --regs)
        if (kTenWidth % (regs * lanes) == 0)
            return regs;
    return 1;
}

#if defined(USE_AVX512)
using Vec = __m512i;
constexpr int kVecLanes = 32;
constexpr int kTileRegs = tile_registers(kVecLanes, 12);
inline Vec vec_load(const int16_t* p) { return _mm512_loadu_si512(p); }
inline void vec_store(int16_t* p, Vec v) { _mm512_storeu_si512(p, v); }
inline Vec vec_add(Vec a, Vec b) { return _mm512_add_epi16(a, b); }
inline Vec vec_sub(Vec a, Vec b) { return _mm512_sub_epi16(a, b); }
#elif defined(USE_AVX2)
using Vec = __m256i;
constexpr int kVecLanes = 16;
constexpr int kTileRegs = tile_registers(kVecLanes, 12);
inline Vec vec_load(const int16_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); }
inline void vec_store(int16_t* p, Vec v) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v); }
inline Vec vec_add(Vec a, Vec b) { return _mm256_add_epi16(a, b); }
inline Vec vec_sub(Vec a, Vec b) { return _mm256_sub_epi16(a, b); }
#elif defined(USE_NEON)
using Vec = int16x8_t;
constexpr int kVecLanes = 8;
constexpr int kTileRegs = tile_registers(kVecLanes, 24);
inline Vec vec_load(const int16_t* p) { return vld1q_s16(p); }
inline void vec_store(int16_t* p, Vec v) { vst1q_s16(p, v); }
inline Vec vec_add(Vec a, Vec b) { return vaddq_s16(a, b); }
inline Vec vec_sub(Vec a, Vec b) { return vsubq_s16(a, b); }
#endif

void apply_changes(const int16_t* src, int16_t* dst, const Changes& changes) {
#if defined(CHIMAERA_SIMD)
    // One tile of the accumulator lives in registers while every row is
    // applied to it, so each accumulator element is loaded and stored once
    // however many rows change. Tiles divide the tension width, so a tile is
    // either entirely inside the tension rows or entirely outside them.
    constexpr int kTile = kVecLanes * kTileRegs;
    static_assert(kAcc % kTile == 0 && kTenWidth % kTile == 0, "tiles must divide both row widths");

    for (int offset = 0; offset < kAcc; offset += kTile) {
        Vec reg[kTileRegs];
        for (int r = 0; r < kTileRegs; ++r)
            reg[r] = vec_load(src + offset + r * kVecLanes);

        auto add_rows = [&](const int16_t* const* rows, int count) {
            for (int i = 0; i < count; ++i) {
                const int16_t* row = rows[i] + offset;
                for (int r = 0; r < kTileRegs; ++r)
                    reg[r] = vec_add(reg[r], vec_load(row + r * kVecLanes));
            }
        };
        auto sub_rows = [&](const int16_t* const* rows, int count) {
            for (int i = 0; i < count; ++i) {
                const int16_t* row = rows[i] + offset;
                for (int r = 0; r < kTileRegs; ++r)
                    reg[r] = vec_sub(reg[r], vec_load(row + r * kVecLanes));
            }
        };
        add_rows(changes.kps_add.rows, changes.kps_add.count);
        sub_rows(changes.kps_sub.rows, changes.kps_sub.count);
        if (offset < kTenWidth) {
            add_rows(changes.ten_add.rows, changes.ten_add.count);
            sub_rows(changes.ten_sub.rows, changes.ten_sub.count);
        }

        for (int r = 0; r < kTileRegs; ++r)
            vec_store(dst + offset + r * kVecLanes, reg[r]);
    }
#else
    if (dst != src)
        std::memcpy(dst, src, kAcc * sizeof(int16_t));
    auto apply = [&](const int16_t* const* rows, int count, int width, int sign) {
        for (int i = 0; i < count; ++i)
            for (int j = 0; j < width; ++j)
                dst[j] = static_cast<int16_t>(dst[j] + sign * rows[i][j]);
    };
    apply(changes.kps_add.rows, changes.kps_add.count, kAcc, 1);
    apply(changes.kps_sub.rows, changes.kps_sub.count, kAcc, -1);
    apply(changes.ten_add.rows, changes.ten_add.count, kTenWidth, 1);
    apply(changes.ten_sub.rows, changes.ten_sub.count, kTenWidth, -1);
#endif
}

// ---------------------------------------------------------------------------
// Incremental accumulators
// ---------------------------------------------------------------------------

constexpr NnueFeatures make_no_features() {
    NnueFeatures f{};
    for (auto& square : f.board)
        square = -1;
    return f;
}

// The empty board: what the bias alone is the accumulator of.
constexpr NnueFeatures kNoFeatures = make_no_features();

// Row offset of each piece inside one king bucket of the piece-square block
// and inside one flag of the tension block, by perspective. Index 15 is the
// empty square (-1 & 15); it and the kings' tension entries are never used
// for a row that is kept.
struct PlaneTable {
    int kps[2][16];
    int ten[2][16];
};

constexpr PlaneTable make_plane_table() {
    PlaneTable table{};
    for (int perspective = 0; perspective < 2; ++perspective) {
        for (int piece = 0; piece < 12; ++piece) {
            const int rel = (piece / 6) != perspective;
            const int type = piece % 6;
            table.kps[perspective][piece] = (rel * 6 + type) * 64;
            table.ten[perspective][piece] = type == 5 ? 0 : (rel * 5 + type) * 64;
        }
    }
    return table;
}

constexpr PlaneTable kPlane = make_plane_table();

// Rows that turn an accumulator for `from` into one for `to`, both seen
// through `view`. The two positions need not be related by a move: any pair
// sharing a king bucket and mirror can be bridged.
void collect_changes(const Network& net, const View& view, int perspective,
                     const NnueFeatures& from, const NnueFeatures& to, Changes& changes) {
    uint64_t moved = 0;  // squares whose occupant differs
    for (int piece = P; piece <= k; ++piece)
        moved |= from.pieces[piece] ^ to.pieces[piece];

    const int16_t* kps = net.kps + static_cast<std::size_t>(view.bucket * kKpsPlane) * kAcc;
    const int* kps_plane = kPlane.kps[perspective];
    for (uint64_t bb = moved; bb; bb &= bb - 1) {
        const int square = lsb(bb);
        const int oriented = square ^ view.orient;
        const int before = from.board[static_cast<std::size_t>(square)];
        const int after = to.board[static_cast<std::size_t>(square)];
        changes.kps_sub.push_if(kps + (kps_plane[before & 15] + oriented) * kAcc, before >= 0);
        changes.kps_add.push_if(kps + (kps_plane[after & 15] + oriented) * kAcc, after >= 0);
    }

    const int* ten_plane = kPlane.ten[perspective];
    for (int flag = 0; flag < kTenFlags; ++flag) {
        const uint64_t flagged_before = from.tension[flag];
        const uint64_t flagged_after = to.tension[flag];
        // A tension row changes where the flag changed, or where it is set and
        // the piece carrying it is a different one.
        const uint64_t touched = (flagged_before ^ flagged_after) | ((flagged_before | flagged_after) & moved);
        const int16_t* ten = net.ten + static_cast<std::size_t>(flag * kTenPlane) * kTenWidth;
        for (uint64_t bb = touched; bb; bb &= bb - 1) {
            const int square = lsb(bb);
            const int oriented = square ^ view.orient;
            const int before = from.board[static_cast<std::size_t>(square)];
            const int after = to.board[static_cast<std::size_t>(square)];
            changes.ten_sub.push_if(ten + (ten_plane[before & 15] + oriented) * kTenWidth, (flagged_before >> square) & 1);
            changes.ten_add.push_if(ten + (ten_plane[after & 15] + oriented) * kTenWidth, (flagged_after >> square) & 1);
        }
    }
}

// Cost of building `f`'s accumulator from the bias, in Changes::cost units.
inline int rebuild_cost(const NnueFeatures& f) {
    return 2 * count_bits(colour_pieces(f, white) | colour_pieces(f, black)) +
           count_bits(f.tension[0]) + count_bits(f.tension[1]) + count_bits(f.tension[2]);
}

// Materializes one perspective's accumulator for `ply`, whose features must be
// ready. The source is the nearest ancestor already computed for the same king
// bucket and mirror - however many plies back, intermediate plies are never
// touched - and otherwise the refresh-cache entry for that bucket and mirror.
void update_accumulator(thrawn::Position* pos, int ply, int perspective, const Network& net) {
    NnueState& state = pos->nnue_stack[static_cast<std::size_t>(ply)];
    const NnueFeatures& to = state.features;
    const View view = make_view(perspective, king_square(to, perspective));

    const int16_t* source = nullptr;
    const NnueFeatures* from = nullptr;
    for (int i = ply - 1; i >= 0; --i) {
        const NnueState& ancestor = pos->nnue_stack[static_cast<std::size_t>(i)];
        const int holder = ancestor.acc_ply[perspective];
        if (holder < 0)
            continue;
        if (make_view(perspective, king_square(ancestor.features, perspective)).key == view.key) {
            source = pos->nnue_stack[static_cast<std::size_t>(holder)].acc[perspective].data();
            from = &ancestor.features;
        }
        break;
    }

    NnueRefreshEntry* entry = nullptr;
    if (source == nullptr) {
        entry = &pos->nnue_stack.refresh_cache().entries[perspective][static_cast<std::size_t>(view.key)];
        if (entry->generation != net.generation) {
            // An unused entry is the accumulator of the empty board.
            std::memcpy(entry->acc.data(), net.acc_bias, sizeof(entry->acc));
            entry->features = kNoFeatures;
            entry->generation = net.generation;
        }
        source = entry->acc.data();
        from = &entry->features;
    }

    Changes changes;
    collect_changes(net, view, perspective, *from, to, changes);
    if (changes.cost() > rebuild_cost(to)) {
        // Further from the source than from the empty board: build from the bias.
        changes.clear();
        collect_changes(net, view, perspective, kNoFeatures, to, changes);
        source = net.acc_bias;
    }

    int16_t* dst = state.acc[perspective].data();
    apply_changes(source, dst, changes);
    state.acc_ply[perspective] = static_cast<int8_t>(ply);

    if (entry != nullptr) {
        std::memcpy(entry->acc.data(), dst, sizeof(entry->acc));
        entry->features = to;
    }
}

// ---------------------------------------------------------------------------
// int8 dot-product kernel, shared by the encoder's output layer and L1
// ---------------------------------------------------------------------------

#if defined(USE_AVX512)
using Sum = __m512i;
using Chunk = __m512i;
constexpr int kSumLanes = 16;
inline Sum sum_load(const int32_t* p) { return _mm512_loadu_si512(p); }
inline void sum_store(int32_t* p, Sum v) { _mm512_storeu_si512(p, v); }
inline Sum sum_zero() { return _mm512_setzero_si512(); }
inline Sum sum_add(Sum a, Sum b) { return _mm512_add_epi32(a, b); }
inline Chunk chunk_broadcast(uint32_t bytes) { return _mm512_set1_epi32(static_cast<int>(bytes)); }
inline Sum dot4_add(Sum sum, Chunk in, const int8_t* w) {
    const __m512i weights = _mm512_loadu_si512(w);
#if defined(__AVX512VNNI__)
    return _mm512_dpbusd_epi32(sum, in, weights);
#else
    return _mm512_add_epi32(sum, _mm512_madd_epi16(_mm512_maddubs_epi16(in, weights), _mm512_set1_epi16(1)));
#endif
}
#elif defined(USE_AVX2)
using Sum = __m256i;
using Chunk = __m256i;
constexpr int kSumLanes = 8;
inline Sum sum_load(const int32_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); }
inline void sum_store(int32_t* p, Sum v) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v); }
inline Sum sum_zero() { return _mm256_setzero_si256(); }
inline Sum sum_add(Sum a, Sum b) { return _mm256_add_epi32(a, b); }
inline Chunk chunk_broadcast(uint32_t bytes) { return _mm256_set1_epi32(static_cast<int>(bytes)); }
inline Sum dot4_add(Sum sum, Chunk in, const int8_t* w) {
    const __m256i weights = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w));
    return _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_maddubs_epi16(in, weights), _mm256_set1_epi16(1)));
}
#elif defined(USE_NEON)
using Sum = int32x4_t;
using Chunk = int8x16_t;
constexpr int kSumLanes = 4;
inline Sum sum_load(const int32_t* p) { return vld1q_s32(p); }
inline void sum_store(int32_t* p, Sum v) { vst1q_s32(p, v); }
inline Sum sum_zero() { return vdupq_n_s32(0); }
inline Sum sum_add(Sum a, Sum b) { return vaddq_s32(a, b); }
inline Chunk chunk_broadcast(uint32_t bytes) { return vreinterpretq_s8_u32(vdupq_n_u32(bytes)); }
inline Sum dot4_add(Sum sum, Chunk in, const int8_t* w) {
    const int8x16_t weights = vld1q_s8(w);
#if defined(__ARM_FEATURE_DOTPROD)
    return vdotq_s32(sum, in, weights);
#else
    const int16x8_t lo = vmull_s8(vget_low_s8(in), vget_low_s8(weights));
    const int16x8_t hi = vmull_high_s8(in, weights);
    return vpadalq_s16(sum, vpaddq_s16(lo, hi));
#endif
}
#endif
// dot4_add: sum[lane] += in[4 * lane + t] * w[4 * lane + t] over t = 0..3, with
// `in` one 4-byte chunk of unsigned inputs repeated in every lane. Every input
// is at most 127, which is what keeps the int16 intermediates of the
// non-VNNI x86 form from saturating and lets NEON treat the bytes as signed.

#if defined(CHIMAERA_SIMD)
inline uint32_t load_chunk(const uint8_t* bytes, int chunk) {
    uint32_t value;
    std::memcpy(&value, bytes + 4 * chunk, sizeof(value));
    return value;
}
#endif

// ---------------------------------------------------------------------------
// Pawn encoder
//
//   hidden = pk1b + pk1w * inputs                         int16, wrapping
//   s      = clamp(hidden, 0, 255)^2 >> 9                 0..127
//   gate   = clamp((pk2b + pk2w * s + 16) >> 5, int16)    accumulator scale
// ---------------------------------------------------------------------------

void encoder_hidden(const Network& net, const NnueFeatures& f, int perspective, uint8_t* s) {
    alignas(kAlign) int16_t hidden[kPkHidden];
    std::memcpy(hidden, net.pk1b, sizeof(hidden));
    for_each_feature(
        f, perspective, [](int) {}, [](int) {},
        [&](int index) {
            const int16_t* row = net.pk1w + index * kPkHidden;
            for (int j = 0; j < kPkHidden; ++j)
                hidden[j] = static_cast<int16_t>(hidden[j] + row[j]);
        });
    for (int j = 0; j < kPkHidden; ++j) {
        const int h = std::clamp<int>(hidden[j], 0, kActOne);
        s[j] = static_cast<uint8_t>((h * h) >> kPkSquareShift);
    }
}

inline void encoder_narrow(const int32_t* sum, int16_t* gate) {
    for (int i = 0; i < kHalf; ++i)
        gate[i] = static_cast<int16_t>(
            std::clamp<int32_t>((sum[i] + (1 << (kPkOutShift - 1))) >> kPkOutShift, INT16_MIN, INT16_MAX));
}

void compute_gate(const Network& net, const NnueFeatures& f, int perspective, int16_t* gate) {
    alignas(kAlign) uint8_t s[kPkHidden];
    encoder_hidden(net, f, perspective, s);

    alignas(kAlign) int32_t sum[kHalf];
#if defined(CHIMAERA_SIMD)
    // 64 outputs stay in registers while every chunk of hidden units is
    // applied to them. Chunks whose four units are all inactive are skipped.
    constexpr int kTile = 64;
    constexpr int kRegs = kTile / kSumLanes;
    for (int base = 0; base < kHalf; base += kTile) {
        Sum reg[kRegs];
        for (int r = 0; r < kRegs; ++r)
            reg[r] = sum_load(net.pk2b + base + r * kSumLanes);
        for (int chunk = 0; chunk < kPkChunks; ++chunk) {
            const uint32_t bytes = load_chunk(s, chunk);
            if (bytes == 0)
                continue;
            const Chunk in = chunk_broadcast(bytes);
            const int8_t* w = net.pk2w[chunk] + base * 4;
            for (int r = 0; r < kRegs; ++r)
                reg[r] = dot4_add(reg[r], in, w + r * kSumLanes * 4);
        }
        for (int r = 0; r < kRegs; ++r)
            sum_store(sum + base + r * kSumLanes, reg[r]);
    }
#else
    for (int i = 0; i < kHalf; ++i) {
        int32_t total = net.pk2b[i];
        for (int j = 0; j < kPkHidden; ++j)
            total += s[j] * net.pk2w[j / 4][i * 4 + j % 4];
        sum[i] = total;
    }
#endif
    encoder_narrow(sum, gate);
}

// What the encoder's output depends on besides the pawns.
inline uint32_t encoder_context(const NnueFeatures& f, int perspective) {
    const View view = make_view(perspective, king_square(f, perspective));
    return static_cast<uint32_t>(view.own_zone) |
           static_cast<uint32_t>(their_zone(view, king_square(f, perspective ^ 1))) << 1 |
           static_cast<uint32_t>(view.mirrored) << 3 |
           static_cast<uint32_t>(perspective) << 4;
}

// The encoder's output for one perspective, from the cache when this pawn
// structure and king-zone context has been seen. The returned pointer is only
// valid until the next call with the same cache.
// Full-avalanche 64-bit mixer (the MurmurHash3 finaliser).
inline uint64_t mix64(uint64_t v) {
    v ^= v >> 33;
    v *= 0xFF51AFD7ED558CCDULL;
    v ^= v >> 33;
    v *= 0xC4CEB9FE1A85EC53ULL;
    v ^= v >> 33;
    return v;
}

// The cache slot of one perspective's pawn structure. Every pawn square has
// to reach the index: the low bits of a plain product depend only on the low
// bits of its factors, which would leave half the board out of the slot.
inline NnuePkEntry& encoder_slot(NnuePkCache& cache, const NnueFeatures& f, uint32_t context) {
    const uint64_t hash = mix64(f.pieces[P] ^ mix64(f.pieces[p] + 0x9E3779B97F4A7C15ULL * (context + 1)));
    return cache.entries[hash & (thrawn::NNUE_PK_CACHE_SIZE - 1)];
}

// The gate of a network without a pawn encoder.
alignas(kAlign) constexpr int16_t kZeroGate[kHalf] = {};

const int16_t* cached_gate(NnuePkCache& cache, const Network& net, const NnueFeatures& f, int perspective) {
    const uint64_t white_pawns = f.pieces[P];
    const uint64_t black_pawns = f.pieces[p];
    const uint32_t context = encoder_context(f, perspective);
    NnuePkEntry& entry = encoder_slot(cache, f, context);

    ++cache.probes;
    if (entry.generation != net.generation || entry.white_pawns != white_pawns ||
        entry.black_pawns != black_pawns || entry.context != context) {
        ++cache.misses;
        compute_gate(net, f, perspective, entry.embedding.data());
        entry.white_pawns = white_pawns;
        entry.black_pawns = black_pawns;
        entry.context = context;
        entry.generation = net.generation;
    }
    return entry.embedding.data();
}

// ---------------------------------------------------------------------------
// Forward pass
// ---------------------------------------------------------------------------

struct Trace {
    int bucket = 0;
    std::array<uint8_t, kAcc> x{};
    std::array<int32_t, kL1> l1{};
    std::array<int32_t, kL2> l2{};
    int32_t out = 0;
    int cp = 0;
};

// out[i] = (clamp(acc[i], 0, 255) * clamp(acc[i + 384] + gate[i], 0, 255)) >> 9
//
// The vector versions clamp only the first factor on both sides: a negative
// second factor makes the product negative and the unsigned narrowing at the
// end takes it to 0, which is what clamping it first would have given.
void pairwise(const int16_t* acc, const int16_t* gate, uint8_t* out) {
#if defined(USE_AVX512)
    const __m512i zero = _mm512_setzero_si512();
    const __m512i one = _mm512_set1_epi16(kActOne);
    const __m512i order = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
    for (int i = 0; i < kHalf; i += 64) {
        __m512i a0 = _mm512_loadu_si512(acc + i);
        __m512i a1 = _mm512_loadu_si512(acc + i + 32);
        __m512i g0 = _mm512_adds_epi16(_mm512_loadu_si512(acc + kHalf + i), _mm512_loadu_si512(gate + i));
        __m512i g1 = _mm512_adds_epi16(_mm512_loadu_si512(acc + kHalf + i + 32), _mm512_loadu_si512(gate + i + 32));
        a0 = _mm512_slli_epi16(_mm512_max_epi16(_mm512_min_epi16(a0, one), zero), 16 - kPairShift);
        a1 = _mm512_slli_epi16(_mm512_max_epi16(_mm512_min_epi16(a1, one), zero), 16 - kPairShift);
        const __m512i p0 = _mm512_mulhi_epi16(a0, _mm512_min_epi16(g0, one));
        const __m512i p1 = _mm512_mulhi_epi16(a1, _mm512_min_epi16(g1, one));
        _mm512_storeu_si512(out + i, _mm512_permutexvar_epi64(order, _mm512_packus_epi16(p0, p1)));
    }
#elif defined(USE_AVX2)
    const __m256i zero = _mm256_setzero_si256();
    const __m256i one = _mm256_set1_epi16(kActOne);
    for (int i = 0; i < kHalf; i += 32) {
        __m256i a0 = vec_load(acc + i);
        __m256i a1 = vec_load(acc + i + 16);
        const __m256i g0 = _mm256_adds_epi16(vec_load(acc + kHalf + i), vec_load(gate + i));
        const __m256i g1 = _mm256_adds_epi16(vec_load(acc + kHalf + i + 16), vec_load(gate + i + 16));
        a0 = _mm256_slli_epi16(_mm256_max_epi16(_mm256_min_epi16(a0, one), zero), 16 - kPairShift);
        a1 = _mm256_slli_epi16(_mm256_max_epi16(_mm256_min_epi16(a1, one), zero), 16 - kPairShift);
        const __m256i p0 = _mm256_mulhi_epi16(a0, _mm256_min_epi16(g0, one));
        const __m256i p1 = _mm256_mulhi_epi16(a1, _mm256_min_epi16(g1, one));
        const __m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(p0, p1), 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), packed);
    }
#elif defined(USE_NEON)
    const int16x8_t zero = vdupq_n_s16(0);
    const int16x8_t one = vdupq_n_s16(kActOne);
    for (int i = 0; i < kHalf; i += 16) {
        int16x8_t a0 = vld1q_s16(acc + i);
        int16x8_t a1 = vld1q_s16(acc + i + 8);
        const int16x8_t g0 = vqaddq_s16(vld1q_s16(acc + kHalf + i), vld1q_s16(gate + i));
        const int16x8_t g1 = vqaddq_s16(vld1q_s16(acc + kHalf + i + 8), vld1q_s16(gate + i + 8));
        // vqdmulh doubles the product, so the pre-shift is one bit shorter.
        a0 = vshlq_n_s16(vmaxq_s16(vminq_s16(a0, one), zero), 15 - kPairShift);
        a1 = vshlq_n_s16(vmaxq_s16(vminq_s16(a1, one), zero), 15 - kPairShift);
        const int16x8_t p0 = vqdmulhq_s16(a0, vminq_s16(g0, one));
        const int16x8_t p1 = vqdmulhq_s16(a1, vminq_s16(g1, one));
        vst1q_u8(out + i, vcombine_u8(vqmovun_s16(p0), vqmovun_s16(p1)));
    }
#else
    for (int i = 0; i < kHalf; ++i) {
        const int a = std::clamp<int>(acc[i], 0, kActOne);
        const int g = std::clamp<int>(acc[kHalf + i] + gate[i], 0, kActOne);
        out[i] = static_cast<uint8_t>((a * g) >> kPairShift);
    }
#endif
}

// For every 8-bit mask: the positions of its set bits in ascending order.
struct NonzeroTable {
    alignas(16) uint16_t index[256][8];
    uint8_t count[256];
};

constexpr NonzeroTable make_nonzero_table() {
    NonzeroTable table{};
    for (int mask = 0; mask < 256; ++mask) {
        int n = 0;
        for (int bit = 0; bit < 8; ++bit)
            if (mask & (1 << bit))
                table.index[mask][n++] = static_cast<uint16_t>(bit);
        table.count[mask] = static_cast<uint8_t>(n);
    }
    return table;
}

constexpr NonzeroTable kNonzero = make_nonzero_table();

// Appends `base + bit` for each set bit of `mask`. Always writes 8 entries.
inline int emit_chunks(uint16_t* out, int n, unsigned mask, int base) {
#if defined(USE_AVX2) || defined(USE_AVX512)
    const __m128i indices = _mm_load_si128(reinterpret_cast<const __m128i*>(kNonzero.index[mask]));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out + n),
                     _mm_add_epi16(indices, _mm_set1_epi16(static_cast<short>(base))));
#elif defined(USE_NEON)
    vst1q_u16(out + n, vaddq_u16(vld1q_u16(kNonzero.index[mask]), vdupq_n_u16(static_cast<uint16_t>(base))));
#else
    for (int i = 0; i < 8; ++i)
        out[n + i] = static_cast<uint16_t>(kNonzero.index[mask][i] + base);
#endif
    return n + kNonzero.count[mask];
}

// Indices of the non-zero 4-byte chunks of x, ascending. `out` needs 8 entries
// of slack.
int find_nonzero_chunks(const uint8_t* x, uint16_t* out) {
    int n = 0;
#if defined(USE_AVX512)
    for (int i = 0; i < kAcc; i += 64) {
        const __m512i v = _mm512_loadu_si512(x + i);
        const unsigned mask = _mm512_test_epi32_mask(v, v);
        n = emit_chunks(out, n, mask & 0xFF, i / 4);
        n = emit_chunks(out, n, mask >> 8, i / 4 + 8);
    }
#elif defined(USE_AVX2)
    // Every byte is at most 127, so a chunk is non-zero exactly when it is
    // positive as an int32.
    const __m256i zero = _mm256_setzero_si256();
    for (int i = 0; i < kAcc; i += 32) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
        const unsigned mask = static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(v, zero))));
        n = emit_chunks(out, n, mask, i / 4);
    }
#elif defined(USE_NEON)
    alignas(16) static constexpr uint32_t kBit[4] = {1, 2, 4, 8};
    const uint32x4_t bits = vld1q_u32(kBit);
    for (int i = 0; i < kAcc; i += 32) {
        const uint32x4_t lo = vreinterpretq_u32_u8(vld1q_u8(x + i));
        const uint32x4_t hi = vreinterpretq_u32_u8(vld1q_u8(x + i + 16));
        const unsigned mask = vaddvq_u32(vandq_u32(vtstq_u32(lo, lo), bits)) |
                              vaddvq_u32(vandq_u32(vtstq_u32(hi, hi), bits)) << 4;
        n = emit_chunks(out, n, mask, i / 4);
    }
#else
    for (int c = 0; c < kL1Chunks; c += 8) {
        unsigned mask = 0;
        for (int i = 0; i < 8; ++i) {
            uint32_t chunk;
            std::memcpy(&chunk, x + 4 * (c + i), sizeof(chunk));
            mask |= static_cast<unsigned>(chunk != 0) << i;
        }
        n = emit_chunks(out, n, mask, c);
    }
#endif
    return n;
}

// l1 = bias + W * x over the non-zero chunks only. One chunk of input meets one
// 64-byte row of weights: four int8 weights for each of the 16 outputs.
void l1_forward(const Network& net, int bucket, const uint8_t* x, int32_t* l1) {
    uint16_t chunks[kL1Chunks + 8];
    const int count = find_nonzero_chunks(x, chunks);
    const int8_t* weights = &net.l1w[bucket][0][0];
    const int32_t* bias = net.l1b[bucket];

#if defined(CHIMAERA_SIMD)
    // Two sets of sums, fed alternately, so consecutive chunks do not wait on
    // each other's accumulation.
    constexpr int kRegs = kL1 / kSumLanes;
    Sum sum[2][kRegs];
    for (int r = 0; r < kRegs; ++r) {
        sum[0][r] = sum_load(bias + r * kSumLanes);
        sum[1][r] = sum_zero();
    }
    auto step = [&](Sum* into, int chunk) {
        const Chunk in = chunk_broadcast(load_chunk(x, chunk));
        const int8_t* w = weights + chunk * (kL1 * 4);
        for (int r = 0; r < kRegs; ++r)
            into[r] = dot4_add(into[r], in, w + r * kSumLanes * 4);
    };
    int i = 0;
    for (; i + 1 < count; i += 2) {
        step(sum[0], chunks[i]);
        step(sum[1], chunks[i + 1]);
    }
    if (i < count)
        step(sum[0], chunks[i]);
    for (int r = 0; r < kRegs; ++r)
        sum_store(l1 + r * kSumLanes, sum_add(sum[0][r], sum[1][r]));
#else
    for (int o = 0; o < kL1; ++o)
        l1[o] = bias[o];
    for (int i = 0; i < count; ++i) {
        const int chunk = chunks[i];
        const int8_t* w = weights + chunk * (kL1 * 4);
        for (int o = 0; o < kL1; ++o)
            for (int t = 0; t < 4; ++t)
                l1[o] += x[4 * chunk + t] * w[o * 4 + t];
    }
#endif
}

// l2 = bias + W * y. Inputs are taken two at a time: each weight row holds,
// for every output, the pair of weights that meets one pair of inputs, which
// is the shape of an int16 multiply-add.
void l2_forward(const Network& net, int bucket, const int16_t* y, int32_t* l2) {
    const int32_t* bias = net.l2b[bucket];
#if defined(USE_AVX512)
    __m512i sum0 = _mm512_loadu_si512(bias);
    __m512i sum1 = _mm512_loadu_si512(bias + 16);
    for (int pair = 0; pair < kL2In / 2; ++pair) {
        int32_t in;
        std::memcpy(&in, y + 2 * pair, sizeof(in));
        const __m512i v = _mm512_set1_epi32(in);
        const int16_t* w = net.l2w[bucket][pair];
        sum0 = _mm512_add_epi32(sum0, _mm512_madd_epi16(v, _mm512_loadu_si512(w)));
        sum1 = _mm512_add_epi32(sum1, _mm512_madd_epi16(v, _mm512_loadu_si512(w + 32)));
    }
    _mm512_storeu_si512(l2, sum0);
    _mm512_storeu_si512(l2 + 16, sum1);
#elif defined(USE_AVX2)
    __m256i sum[4];
    for (int r = 0; r < 4; ++r)
        sum[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bias + 8 * r));
    for (int pair = 0; pair < kL2In / 2; ++pair) {
        int32_t in;
        std::memcpy(&in, y + 2 * pair, sizeof(in));
        const __m256i v = _mm256_set1_epi32(in);
        const int16_t* w = net.l2w[bucket][pair];
        for (int r = 0; r < 4; ++r)
            sum[r] = _mm256_add_epi32(sum[r], _mm256_madd_epi16(v, vec_load(w + 16 * r)));
    }
    for (int r = 0; r < 4; ++r)
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(l2 + 8 * r), sum[r]);
#elif defined(USE_NEON)
    int32x4_t sum[8];
    for (int r = 0; r < 8; ++r)
        sum[r] = vld1q_s32(bias + 4 * r);
    for (int pair = 0; pair < kL2In / 2; ++pair) {
        const int16_t a = y[2 * pair];
        const int16_t b = y[2 * pair + 1];
        const int16_t* w = net.l2w[bucket][pair];
        for (int r = 0; r < 4; ++r) {
            const int16x8x2_t wr = vld2q_s16(w + 16 * r);  // val[0]: weights of a, val[1]: weights of b
            sum[2 * r] = vmlal_n_s16(sum[2 * r], vget_low_s16(wr.val[0]), a);
            sum[2 * r + 1] = vmlal_high_n_s16(sum[2 * r + 1], wr.val[0], a);
            sum[2 * r] = vmlal_n_s16(sum[2 * r], vget_low_s16(wr.val[1]), b);
            sum[2 * r + 1] = vmlal_high_n_s16(sum[2 * r + 1], wr.val[1], b);
        }
    }
    for (int r = 0; r < 8; ++r)
        vst1q_s32(l2 + 4 * r, sum[r]);
#else
    for (int o = 0; o < kL2; ++o)
        l2[o] = bias[o];
    for (int pair = 0; pair < kL2In / 2; ++pair) {
        const int a = y[2 * pair];
        const int b = y[2 * pair + 1];
        const int16_t* w = net.l2w[bucket][pair];
        for (int o = 0; o < kL2; ++o)
            l2[o] += a * w[2 * o] + b * w[2 * o + 1];
    }
#endif
}

// Each L1 output feeds the next layer twice: clipped, and squared (which keeps
// the magnitude of a negative pre-activation).
//   y[o]      = clamp(l1[o], 0, 8128) >> 3
//   y[16 + o] = min(|l1[o]|, 8128)^2 >> 16
void l1_activate(const int32_t* l1, int16_t* y) {
#if defined(USE_AVX512)
    const __m512i v = _mm512_loadu_si512(l1);
    const __m512i one = _mm512_set1_epi32(kL1Clamp);
    const __m512i clipped = _mm512_srai_epi32(_mm512_min_epi32(_mm512_max_epi32(v, _mm512_setzero_si512()), one), kL1CreluShift);
    const __m512i m = _mm512_min_epi32(_mm512_abs_epi32(v), one);
    const __m512i squared = _mm512_srli_epi32(_mm512_mullo_epi32(m, m), kL1SquareShift);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(y), _mm512_cvtepi32_epi16(clipped));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + kL1), _mm512_cvtepi32_epi16(squared));
#elif defined(USE_AVX2)
    const __m256i one = _mm256_set1_epi32(kL1Clamp);
    for (int r = 0; r < kL1 / 8; ++r) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(l1 + 8 * r));
        const __m256i clipped = _mm256_srai_epi32(_mm256_min_epi32(_mm256_max_epi32(v, _mm256_setzero_si256()), one), kL1CreluShift);
        const __m256i m = _mm256_min_epi32(_mm256_abs_epi32(v), one);
        const __m256i squared = _mm256_srli_epi32(_mm256_mullo_epi32(m, m), kL1SquareShift);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y + 8 * r),
                         _mm_packs_epi32(_mm256_castsi256_si128(clipped), _mm256_extracti128_si256(clipped, 1)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(y + kL1 + 8 * r),
                         _mm_packs_epi32(_mm256_castsi256_si128(squared), _mm256_extracti128_si256(squared, 1)));
    }
#elif defined(USE_NEON)
    const int32x4_t one = vdupq_n_s32(kL1Clamp);
    for (int r = 0; r < kL1 / 4; ++r) {
        const int32x4_t v = vld1q_s32(l1 + 4 * r);
        const int32x4_t clipped = vshrq_n_s32(vminq_s32(vmaxq_s32(v, vdupq_n_s32(0)), one), kL1CreluShift);
        const int32x4_t m = vminq_s32(vabsq_s32(v), one);
        const int32x4_t squared = vshrq_n_s32(vmulq_s32(m, m), kL1SquareShift);
        vst1_s16(y + 4 * r, vmovn_s32(clipped));
        vst1_s16(y + kL1 + 4 * r, vmovn_s32(squared));
    }
#else
    for (int o = 0; o < kL1; ++o) {
        const int32_t v = l1[o];
        const int32_t m = std::min<int32_t>(v < 0 ? -v : v, kL1Clamp);
        y[o] = static_cast<int16_t>(std::clamp<int32_t>(v, 0, kL1Clamp) >> kL1CreluShift);
        y[kL1 + o] = static_cast<int16_t>((m * m) >> kL1SquareShift);
    }
#endif
}

// out = bias + w . (clamp(l2, 0, 1016 << 12) >> 12)
int32_t l3_forward(const Network& net, int bucket, const int32_t* l2) {
    const int16_t* w = net.l3w[bucket];
    int32_t out = net.l3b[bucket];
#if defined(USE_AVX512)
    // The activation fits in the low int16 of its lane and the weight is
    // sign-extended into its own, so an int16 multiply-add is their product.
    __m512i sum = _mm512_setzero_si512();
    for (int r = 0; r < kL2 / 16; ++r) {
        const __m512i v = _mm512_loadu_si512(l2 + 16 * r);
        const __m512i z = _mm512_srai_epi32(_mm512_min_epi32(_mm512_max_epi32(v, _mm512_setzero_si512()), _mm512_set1_epi32(kL2Clamp)), kL2Shift);
        const __m512i weights = _mm512_cvtepi16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 16 * r)));
        sum = _mm512_add_epi32(sum, _mm512_madd_epi16(z, weights));
    }
    out += _mm512_reduce_add_epi32(sum);
#elif defined(USE_AVX2)
    __m256i sum = _mm256_setzero_si256();
    for (int r = 0; r < kL2 / 8; ++r) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(l2 + 8 * r));
        const __m256i z = _mm256_srai_epi32(_mm256_min_epi32(_mm256_max_epi32(v, _mm256_setzero_si256()), _mm256_set1_epi32(kL2Clamp)), kL2Shift);
        const __m256i weights = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 8 * r)));
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(z, weights));
    }
    __m128i folded = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    folded = _mm_add_epi32(folded, _mm_shuffle_epi32(folded, 0x4E));
    folded = _mm_add_epi32(folded, _mm_shuffle_epi32(folded, 0xB1));
    out += _mm_cvtsi128_si32(folded);
#elif defined(USE_NEON)
    int32x4_t sum = vdupq_n_s32(0);
    for (int r = 0; r < kL2 / 4; ++r) {
        const int32x4_t v = vld1q_s32(l2 + 4 * r);
        const int32x4_t z = vshrq_n_s32(vminq_s32(vmaxq_s32(v, vdupq_n_s32(0)), vdupq_n_s32(kL2Clamp)), kL2Shift);
        sum = vmlaq_s32(sum, z, vmovl_s16(vld1_s16(w + 4 * r)));
    }
    out += vaddvq_s32(sum);
#else
    for (int o = 0; o < kL2; ++o)
        out += (std::clamp<int32_t>(l2[o], 0, kL2Clamp) >> kL2Shift) * w[o];
#endif
    return out;
}

// Everything after the pairwise activation. `x` holds the side to move's half
// first.
int32_t forward_tail(const Network& net, int bucket, const uint8_t* x, Trace* trace) {
    alignas(kAlign) int32_t l1[kL1];
    alignas(kAlign) int16_t y[kL2In];
    alignas(kAlign) int32_t l2[kL2];
    l1_forward(net, bucket, x, l1);
    l1_activate(l1, y);
    l2_forward(net, bucket, y, l2);
    const int32_t out = l3_forward(net, bucket, l2);

    if (trace != nullptr) {
        std::copy(l1, l1 + kL1, trace->l1.begin());
        std::copy(l2, l2 + kL2, trace->l2.begin());
    }
    return out;
}

inline int to_centipawns(const Network& net, int32_t out) {
#ifdef THRAWN_TUNE
    const int64_t cp = static_cast<int64_t>(out) * net.eval_scale * NNUE_TUNE_SCALE_PERCENT /
                       (kOutOne * 100);
#else
    const int64_t cp = static_cast<int64_t>(out) * net.eval_scale / kOutOne;
#endif
    return static_cast<int>(std::clamp<int64_t>(cp, -kMaxEval, kMaxEval));
}

// ---------------------------------------------------------------------------
// From-scratch scalar reference: nothing incremental, nothing cached, no
// vector code. Used for positions outside the accumulator stack and as the
// yardstick for nnue_verify_position.
// ---------------------------------------------------------------------------

void reference_accumulator(const Network& net, const NnueFeatures& f, int perspective, int16_t* acc) {
    std::memcpy(acc, net.acc_bias, kAcc * sizeof(int16_t));
    auto add = [&](const int16_t* row, int width) {
        for (int i = 0; i < width; ++i)
            acc[i] = static_cast<int16_t>(acc[i] + row[i]);
    };
    for_each_feature(
        f, perspective,
        [&](int index) { add(net.kps + static_cast<std::size_t>(index) * kAcc, kAcc); },
        [&](int index) { add(net.ten + static_cast<std::size_t>(index) * kTenWidth, kTenWidth); },
        [](int) {});
}

void reference_gate(const Network& net, const NnueFeatures& f, int perspective, int16_t* gate) {
    uint8_t s[kPkHidden];
    encoder_hidden(net, f, perspective, s);
    int32_t sum[kHalf];
    for (int i = 0; i < kHalf; ++i) {
        sum[i] = net.pk2b[i];
        for (int j = 0; j < kPkHidden; ++j)
            sum[i] += s[j] * net.pk2w[j / 4][i * 4 + j % 4];
    }
    encoder_narrow(sum, gate);
}

void reference_trace(const Network& net, const NnueFeatures& f, int side_to_move, Trace& trace) {
    trace.bucket = output_bucket(f);

    for (int side = 0; side < 2; ++side) {
        const int perspective = side_to_move ^ side;
        int16_t acc[kAcc];
        int16_t gate[kHalf];
        reference_accumulator(net, f, perspective, acc);
        reference_gate(net, f, perspective, gate);
        for (int i = 0; i < kHalf; ++i) {
            const int a = std::clamp<int>(acc[i], 0, kActOne);
            const int g = std::clamp<int>(acc[kHalf + i] + gate[i], 0, kActOne);
            trace.x[static_cast<std::size_t>(side * kHalf + i)] = static_cast<uint8_t>((a * g) >> kPairShift);
        }
    }

    const int b = trace.bucket;
    for (int o = 0; o < kL1; ++o) {
        int32_t sum = net.l1b[b][o];
        for (int i = 0; i < kAcc; ++i)
            sum += trace.x[static_cast<std::size_t>(i)] * net.l1w[b][i / 4][o * 4 + i % 4];
        trace.l1[static_cast<std::size_t>(o)] = sum;
    }

    int32_t y[kL2In];
    for (int o = 0; o < kL1; ++o) {
        const int32_t v = trace.l1[static_cast<std::size_t>(o)];
        const int32_t m = std::min<int32_t>(v < 0 ? -v : v, kL1Clamp);
        y[o] = std::clamp<int32_t>(v, 0, kL1Clamp) >> kL1CreluShift;
        y[kL1 + o] = (m * m) >> kL1SquareShift;
    }

    int32_t out = net.l3b[b];
    for (int o = 0; o < kL2; ++o) {
        int32_t sum = net.l2b[b][o];
        for (int i = 0; i < kL2In; ++i)
            sum += y[i] * net.l2w[b][i / 2][o * 2 + i % 2];
        trace.l2[static_cast<std::size_t>(o)] = sum;
        out += (std::clamp<int32_t>(sum, 0, kL2Clamp) >> kL2Shift) * net.l3w[b][o];
    }
    trace.out = out;
    trace.cp = to_centipawns(net, out);
}

// ---------------------------------------------------------------------------
// Evaluation through the accumulator stack
// ---------------------------------------------------------------------------

inline bool has_both_kings(const thrawn::Position* pos) {
    return pos->piece_bitboards[K] != 0 && pos->piece_bitboards[k] != 0;
}

int evaluate_position(thrawn::Position* pos, const Network& net, Trace* trace) {
    if (!has_both_kings(pos))
        return 0;

    const int ply = pos->ply;
    const int side_to_move = pos->colour_to_move;
    if (ply < 0 || ply > MAX_DEPTH) {
        Trace scratch;
        reference_trace(net, compute_features(pos), side_to_move, trace != nullptr ? *trace : scratch);
        return trace != nullptr ? trace->cp : scratch.cp;
    }

    NnueState& state = pos->nnue_stack[static_cast<std::size_t>(ply)];
    if (!state.features_ready) {
        state.features = compute_features(pos, net.has_tension);
        state.features_ready = true;
    }
    // The encoder cache does not fit in the CPU's caches either: ask for both
    // entries now, so they arrive while the accumulators are brought up to date.
    NnuePkCache& cache = pos->nnue_stack.pk_cache();
    if (net.has_gate)
        for (int perspective = white; perspective <= black; ++perspective)
            prefetch_bytes(&encoder_slot(cache, state.features, encoder_context(state.features, perspective)),
                           sizeof(NnuePkEntry));

    for (int perspective = white; perspective <= black; ++perspective)
        if (state.acc_ply[perspective] < 0)
            update_accumulator(pos, ply, perspective, net);

    // Each half is activated right after its encoder lookup: the second lookup
    // may reuse the cache slot the first one returned.
    alignas(kAlign) uint8_t x[kAcc];
    for (int side = 0; side < 2; ++side) {
        const int perspective = side_to_move ^ side;
        const int holder = state.acc_ply[perspective];
        const int16_t* acc = pos->nnue_stack[static_cast<std::size_t>(holder)].acc[perspective].data();
        const int16_t* gate = net.has_gate ? cached_gate(cache, net, state.features, perspective) : kZeroGate;
        pairwise(acc, gate, x + side * kHalf);
    }

    const int bucket = output_bucket(state.features);
    const int32_t out = forward_tail(net, bucket, x, trace);
    const int cp = to_centipawns(net, out);
    if (trace != nullptr) {
        trace->bucket = bucket;
        std::copy(x, x + kAcc, trace->x.begin());
        trace->out = out;
        trace->cp = cp;
    }
    return cp;
}

template <typename Values>
std::string join(const Values& values) {
    std::string text;
    for (const auto value : values) {
        if (!text.empty())
            text += ',';
        text += std::to_string(value);
    }
    return text;
}

template <typename A, typename B>
bool first_difference(const A& a, const B& b, std::size_t n, std::size_t& at) {
    for (std::size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            at = i;
            return true;
        }
    }
    return false;
}

}  // namespace

// ---------------------------------------------------------------------------
// Public interface
// ---------------------------------------------------------------------------

void nnue_init(const char* evalFile) {
    std::string requested = evalFile == nullptr ? "" : trim_copy(std::string(evalFile));
    if (requested == kEmbeddedEvalFile)
        requested.clear();
    std::string last_error;

    // The default network ships inside the binary, so startup requests nothing
    // and goes straight to it. Only an explicit `setoption name EvalFile`
    // probes the disk, and it still falls back to the embedded network.
    if (!requested.empty()) {
        for (const std::string& candidate : candidate_paths(requested)) {
            std::string error;
            std::unique_ptr<Network> loaded = load_network_from_file(candidate, error);
            if (loaded == nullptr) {
                if (last_error.empty() || error != "could not open file")
                    last_error = candidate + ": " + error;
                continue;
            }
            const std::string name = loaded->name;
            activate_network(std::move(loaded));
            std::cout << "info string Loaded NNUE from " << candidate << " (" << name << ")\n";
            return;
        }
    }

    std::string embedded_error;
    if (std::unique_ptr<Network> loaded = load_embedded_network(embedded_error)) {
        const std::string source = loaded->source;
        activate_network(std::move(loaded));
        std::cout << "info string Loaded embedded default NNUE (" << source << ")";
        if (!requested.empty() && !last_error.empty())
            std::cout << " (EvalFile " << requested << " failed: " << last_error << ")";
        std::cout << "\n";
        return;
    }
    last_error = last_error.empty() ? ("embedded NNUE failed: " + embedded_error)
                                    : (last_error + "; embedded NNUE failed: " + embedded_error);

    {
        std::lock_guard<std::mutex> lock(g_network_mutex);
        g_network_raw.store(nullptr, std::memory_order_release);
        g_network_owner.reset();
    }
    std::cout << "info string Failed to load NNUE (" << last_error << ")\n";
}

bool nnue_loaded() {
    return current_network() != nullptr;
}

std::string nnue_network_name() {
    std::lock_guard<std::mutex> lock(g_network_mutex);
    return g_network_owner == nullptr ? std::string() : g_network_owner->name;
}

int nnue_evaluate(thrawn::Position* pos) {
    const Network* net = current_network();
    if (net == nullptr)
        return 0;
    return evaluate_position(pos, *net, nullptr);
}

void nnue_on_null_move(thrawn::Position* pos, int child_ply) {
    if (child_ply <= 0 || child_ply > MAX_DEPTH)
        return;
    NnueState& child = pos->nnue_stack[static_cast<std::size_t>(child_ply)];
    const NnueState& parent = pos->nnue_stack[static_cast<std::size_t>(child_ply - 1)];
    child.acc_ply = parent.acc_ply;
    child.features_ready = parent.features_ready;
    if (parent.features_ready)
        child.features = parent.features;
}

void nnue_refresh_root(thrawn::Position* pos) {
    pos->nnue_stack[0].invalidate();
}

NnueCacheStats nnue_cache_stats(const thrawn::Position* pos) {
    NnueCacheStats stats;
    if (const NnuePkCache* cache = pos->nnue_stack.pk_cache_if_allocated()) {
        stats.pk_probes = cache->probes;
        stats.pk_misses = cache->misses;
    }
    return stats;
}

std::string nnue_trace_line(thrawn::Position* pos) {
    const Network* net = current_network();
    if (net == nullptr)
        return "NNUE not loaded";
    if (!has_both_kings(pos))
        return "position needs both kings";

    Trace trace;
    evaluate_position(pos, *net, &trace);
    const auto nonzero = std::count_if(trace.x.begin(), trace.x.end(), [](uint8_t v) { return v != 0; });
    return "eval " + std::to_string(trace.cp) + " | out " + std::to_string(trace.out) +
           " | bucket " + std::to_string(trace.bucket) + " | nnz " + std::to_string(nonzero) +
           " | l1 " + join(trace.l1);
}

std::string nnue_feature_line(const thrawn::Position* pos) {
    if (!has_both_kings(pos))
        return "position needs both kings";

    const NnueFeatures features = compute_features(pos);
    std::string text;
    for (int perspective = white; perspective <= black; ++perspective) {
        std::vector<int> kps, ten, pk;
        for_each_feature(
            features, perspective,
            [&](int index) { kps.push_back(index); },
            [&](int index) { ten.push_back(index); },
            [&](int index) { pk.push_back(index); });
        std::sort(kps.begin(), kps.end());
        std::sort(ten.begin(), ten.end());
        std::sort(pk.begin(), pk.end());
        text += perspective == white ? "w" : " ; b";
        text += " kps=" + join(kps) + " ten=" + join(ten) + " pk=" + join(pk);
    }
    return text;
}

bool nnue_verify_position(thrawn::Position* pos, std::string* error) {
    auto fail = [&](const std::string& message) {
        if (error != nullptr)
            *error = message;
        return false;
    };

    const Network* net = current_network();
    if (net == nullptr)
        return fail("NNUE not loaded");
    if (!has_both_kings(pos))
        return fail("position needs both kings");
    if (pos->ply < 0 || pos->ply > MAX_DEPTH)
        return fail("ply outside the accumulator stack");

    Trace fast;
    evaluate_position(pos, *net, &fast);

    const NnueFeatures features = compute_features(pos, net->has_tension);
    Trace reference;
    reference_trace(*net, features, pos->colour_to_move, reference);

    const NnueState& state = pos->nnue_stack[static_cast<std::size_t>(pos->ply)];
    std::size_t at = 0;
    if (state.features.pieces != features.pieces || state.features.tension != features.tension ||
        state.features.board != features.board)
        return fail("stack features do not match the board");
    for (int piece = P; piece <= k; ++piece)
        for (uint64_t bb = features.pieces[piece]; bb; bb &= bb - 1)
            if (features.board[static_cast<std::size_t>(lsb(bb))] != piece)
                return fail("mailbox does not match the piece bitboards");
    for (int perspective = white; perspective <= black; ++perspective) {
        int16_t expected[kAcc];
        reference_accumulator(*net, features, perspective, expected);
        const auto& actual =
            pos->nnue_stack[static_cast<std::size_t>(state.acc_ply[perspective])].acc[perspective];
        if (first_difference(actual, expected, kAcc, at))
            return fail(std::string(perspective == white ? "white" : "black") + " accumulator differs at " +
                        std::to_string(at) + ": " + std::to_string(actual[at]) + " vs " +
                        std::to_string(expected[at]));
    }
    if (fast.bucket != reference.bucket)
        return fail("output bucket differs");
    if (first_difference(fast.x, reference.x, kAcc, at))
        return fail("pairwise output differs at " + std::to_string(at) + ": " + std::to_string(fast.x[at]) +
                    " vs " + std::to_string(reference.x[at]));
    if (first_difference(fast.l1, reference.l1, kL1, at))
        return fail("l1 differs at " + std::to_string(at) + ": " + std::to_string(fast.l1[at]) + " vs " +
                    std::to_string(reference.l1[at]));
    if (first_difference(fast.l2, reference.l2, kL2, at))
        return fail("l2 differs at " + std::to_string(at) + ": " + std::to_string(fast.l2[at]) + " vs " +
                    std::to_string(reference.l2[at]));
    if (fast.out != reference.out || fast.cp != reference.cp)
        return fail("output differs: " + std::to_string(fast.out) + " vs " + std::to_string(reference.out));
    return true;
}

void nnue_debug_check(const thrawn::Position* pos) {
#ifndef DEBUG_BUILD
    (void)pos;
#else
    const Network* net = current_network();
    if (net == nullptr || !has_both_kings(pos) || pos->ply < 0 || pos->ply > MAX_DEPTH)
        return;

    const NnueState& state = pos->nnue_stack[static_cast<std::size_t>(pos->ply)];
    if (!state.features_ready)
        return;
    const NnueFeatures features = compute_features(pos, net->has_tension);
    bool ok = state.features.pieces == features.pieces && state.features.tension == features.tension;
    for (int perspective = white; ok && perspective <= black; ++perspective) {
        const int holder = state.acc_ply[perspective];
        if (holder < 0)
            continue;
        int16_t expected[kAcc];
        reference_accumulator(*net, features, perspective, expected);
        std::size_t at = 0;
        ok = !first_difference(pos->nnue_stack[static_cast<std::size_t>(holder)].acc[perspective], expected, kAcc, at);
    }
    if (!ok) {
        std::cerr << "NNUE parity failure: ply=" << pos->ply << " side=" << pos->colour_to_move << std::endl;
        std::abort();
    }
#endif
}
