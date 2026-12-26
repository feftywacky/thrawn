#include "nnue.h"
#include "move_helpers.h"

#include "bitboard.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <new>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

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
//     accumulator (1024) = bias + piece-square rows + threat rows
//     gate         (512) = pawn encoder: 101 -> 64 (SCReLU) -> 512, cached
//     x[i]               = crelu(acc[i]) * crelu(acc[i + 512] + gate[i])
//
//   Threat rows cover the whole accumulator or only its first half, as the
//   network's header says. In the second case each pairwise product has one
//   factor shaped by threats and one shaped by pawn structure.
//
//   y = [x(side to move), x(other side)] (1024) -> 16 -> [crelu, square] (32)
//   tail: y -> 32 (crelu) -> 1
//
//   L1 and the tail have weights per output bucket. A network may have several
//   tails, summed with weights that the pawn encoder's hidden layer chooses,
//   and one more that estimates the error of the evaluation.
// ---------------------------------------------------------------------------

constexpr int kAcc = thrawn::NNUE_ACC_SIZE;
constexpr int kHalf = thrawn::NNUE_HALF_SIZE;
constexpr int kAlign = thrawn::NNUE_SIMD_ALIGNMENT;

// Piece-square block: (their queen is on the board, king bucket) x
// (own P N B R Q K, their P N B R Q K) x square.
constexpr int kKingBuckets = 8;
constexpr int kKpsBuckets = 2 * kKingBuckets;
constexpr int kKpsPlane = 12 * 64;
constexpr int kKpsInputs = kKpsBuckets * kKpsPlane;

// Threat block: one input per attacker on its square and victim on its square.
constexpr int kThreatInputs = 53312;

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
// Output buckets: (side to move has a queen, other side has a queen) x men.
constexpr int kMenBuckets = 8;
constexpr int kOutputBuckets = 4 * kMenBuckets;
constexpr int kMaxExperts = thrawn::NNUE_MAX_EXPERTS;
constexpr int kL1Chunks = kAcc / 4;  // L1 consumes its input four bytes at a time

// Integer arithmetic (see the spec's "Integer inference" section).
constexpr int kActOne = 255;          // accumulator / encoder hidden "1.0"
constexpr int kPkSquareShift = 9;     // encoder SCReLU: h * h >> 9 -> 0..127
constexpr int kPkOutShift = 5;        // encoder output back to accumulator scale
constexpr int kPairShift = 9;         // pairwise product, rounded to nearest -> 0..127
constexpr int kL1Clamp = 8128;        // L1 "1.0"
constexpr int kL1CreluShift = 3;      // -> 0..1016
constexpr int kL1SquareShift = 16;    // -> 0..1008
constexpr int kL2ActMax = 1016;       // largest L2 input / L3 input
constexpr int kL2Shift = 12;
constexpr int32_t kL2Clamp = kL2ActMax << kL2Shift;
constexpr int64_t kOutOne = 4161600;  // cp = out * eval_scale / kOutOne
constexpr int64_t kMixOne = 33826005000;  // the same for a sum of tails weighted by gates on the L1 scale
constexpr int kDoubtOne = 128;        // tail output 1.0 as an error estimate, in 1/1024 of the win probability
constexpr int kMaxDoubt = 255;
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
constexpr uint32_t kVersion = 2;
constexpr std::size_t kHeaderSize = 64;
constexpr std::size_t kNameSize = 12;
constexpr const char* kEmbeddedEvalFile = "<embedded>";

// Memory for a network. Rows are read from all over it, so it sits on huge
// pages where the system offers them: with small ones, most rows cost a page
// walk on top of the cache misses.
constexpr std::size_t kHugePage = std::size_t{2} << 20;

struct AlignedDelete {
    void operator()(unsigned char* p) const { ::operator delete[](p, std::align_val_t{kHugePage}); }
};
using AlignedBytes = std::unique_ptr<unsigned char[], AlignedDelete>;

AlignedBytes allocate_aligned(std::size_t size) {
    size = (size + kHugePage - 1) / kHugePage * kHugePage;
    AlignedBytes bytes(static_cast<unsigned char*>(::operator new[](size, std::align_val_t{kHugePage})));
#if defined(__linux__)
    madvise(bytes.get(), size, MADV_HUGEPAGE);
#endif
    return bytes;
}

// Order of the accumulator's elements in memory.
//
// Interleaving two int8 rows and summing neighbours widens and adds them in one
// go. On x86 the interleaving works within 128-bit lanes, which leaves the sums
// in a scrambled order; the accumulator, its bias and the encoder's output keep
// that order, and the narrowing at the end of `pairwise` undoes it.
constexpr int kOrderBlock =
#if defined(USE_AVX512)
    64;
#elif defined(USE_AVX2)
    32;
#else
    1;
#endif

// Where element `i` of a row ends up in the accumulator.
constexpr int stored_at(int i) {
    if (kOrderBlock == 1)
        return i;
    const int within = i % kOrderBlock;  // lane * 16 + upper half * 8 + place
    return i - within + (within & 8) / 8 * (kOrderBlock / 2) + (within >> 4) * 8 + (within & 7);
}

// The x86 instruction that applies a pair of rows multiplies unsigned bytes by
// signed ones. The signed ones are the signs of the two rows, so the rows have to
// be unsigned: this is added to every weight when the network is loaded.
constexpr int kRowBias = kOrderBlock == 1 ? 0 : 128;

// Moves `count` values from the order of a row to that of the accumulator.
void store_ordered(const int16_t* values, int16_t* out, int count) {
    constexpr int kStep = kOrderBlock == 1 ? 1 : 8;  // neighbours that stay together
    for (int i = 0; i < count; i += kStep)
        std::memcpy(out + stored_at(i), values + i, kStep * sizeof(int16_t));
}

// L1 activations to one output, per output bucket.
//   l2w[bucket][pair][output * 2 + t]   weight of input 2 * pair + t
struct Tail {
    alignas(kAlign) int16_t l2w[kOutputBuckets][kL2In / 2][kL2 * 2];
    alignas(kAlign) int32_t l2b[kOutputBuckets][kL2];
    alignas(kAlign) int16_t l3w[kOutputBuckets][kL2];
    int32_t l3b[kOutputBuckets];
};

struct Network {
    // The large tables are used in place, in file order, the first two with
    // kRowBias added. Every one starts on a 64-byte boundary of the file, and
    // the file is held 64-byte aligned.
    const int8_t* kps = nullptr;        // [kKpsInputs][kAcc]
    const int8_t* threats = nullptr;    // [kThreatInputs][threat_width]
    const int16_t* pk1w = nullptr;      // [kPkInputs][kPkHidden]
    const int16_t* pk1b = nullptr;      // [kPkHidden]
    const int32_t* pk2b = nullptr;      // [kHalf]

    int threat_width = 0;  // accumulator elements [0, threat_width) get threat rows
    int experts = 1;       // tails that make up the evaluation
    bool has_doubt = false;

    // The small layers are re-laid for the kernels, per output bucket where
    // the layer has buckets:
    //   pk2w[chunk][output * 4 + t]         weight of hidden unit 4 * chunk + t
    //   l1w[bucket][chunk][output * 4 + t]  weight of input 4 * chunk + t
    //   acc_bias                            in the accumulator's order
    alignas(kAlign) int16_t acc_bias[kAcc];
    alignas(kAlign) int8_t pk2w[kPkChunks][kHalf * 4];
    alignas(kAlign) int8_t l1w[kOutputBuckets][kL1Chunks][kL1 * 4];
    alignas(kAlign) int32_t l1b[kOutputBuckets][kL1];
    Tail tail[kMaxExperts];
    Tail doubt_tail;
    // Gates of several tails: [the encoder's perspective is the side to move,
    // or the other side][tail][hidden unit].
    int8_t gate_w[2][kMaxExperts][kPkHidden];
    int32_t gate_b[kMaxExperts];

    int32_t eval_scale = 0;
    // Unique per loaded network; cache entries carry it so one built for
    // another network is never reused. Never 0.
    uint32_t generation = 0;
    std::string name;
    AlignedBytes storage;
};

std::unique_ptr<const Network> g_network;
uint32_t g_next_generation = 1;

const Network* current_network() {
    return g_network.get();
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

// Builds a Network over the file in `data`, which must be 64-byte aligned and
// outlive it. The rows in it are biased on the way.
bool parse_network(unsigned char* data, std::size_t size, Network& net, std::string& error) {
    if (!host_is_little_endian()) {
        error = "big-endian hosts are not supported";
        return false;
    }
    if (size < kHeaderSize || std::memcmp(data, kMagic, sizeof(kMagic)) != 0) {
        error = "not a Chimaera network (bad magic)";
        return false;
    }

    const uint32_t expected[7] = {kVersion, kAcc, kKpsBuckets, kPkHidden, kL1, kL2, kOutputBuckets};
    static const char* const field[7] = {"version", "accumulator", "piece-square buckets", "encoder hidden",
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
    if (net.eval_scale <= 0 || net.eval_scale > 8192) {
        error = "invalid eval scale " + std::to_string(net.eval_scale);
        return false;
    }
    const uint32_t threat_width = read_u32(data + 40);
    const uint32_t experts = read_u32(data + 44);
    const uint32_t doubt_hidden = read_u32(data + 48);
    if ((threat_width != kHalf && threat_width != kAcc) || experts < 1 || experts > kMaxExperts ||
        (doubt_hidden != 0 && doubt_hidden != kL2)) {
        error = "unsupported variant: threat width " + std::to_string(threat_width) + ", tails " +
                std::to_string(experts) + ", error estimate " + std::to_string(doubt_hidden);
        return false;
    }
    net.threat_width = static_cast<int>(threat_width);
    net.experts = static_cast<int>(experts);
    net.has_doubt = doubt_hidden != 0;
    const char* name = reinterpret_cast<const char*>(data + 52);
    net.name.assign(name, strnlen(name, kNameSize));

    std::size_t at = kHeaderSize;
    bool truncated = false;
    auto take = [&](std::size_t bytes) -> unsigned char* {
        unsigned char* p = data + at;
        if (bytes > size - std::min(at, size))
            truncated = true;
        at += bytes;
        return p;
    };
    auto take_i8 = [&](std::size_t n) { return reinterpret_cast<int8_t*>(take(n)); };
    auto take_i16 = [&](std::size_t n) { return reinterpret_cast<const int16_t*>(take(n * sizeof(int16_t))); };
    auto take_i32 = [&](std::size_t n) { return reinterpret_cast<const int32_t*>(take(n * sizeof(int32_t))); };

    const std::size_t kps_weights = static_cast<std::size_t>(kKpsInputs) * kAcc;
    int8_t* kps = take_i8(kps_weights);
    const int16_t* acc_bias = take_i16(kAcc);
    const std::size_t threat_weights = static_cast<std::size_t>(kThreatInputs) * threat_width;
    int8_t* threats = take_i8(threat_weights);
    net.pk1w = take_i16(kPkInputs * kPkHidden);
    net.pk1b = take_i16(kPkHidden);
    const int8_t* pk2w = take_i8(kPkHidden * kHalf);            // [hidden][output]
    net.pk2b = take_i32(kHalf);
    const int8_t* l1w = take_i8(kAcc * kOutputBuckets * kL1);   // [input][bucket][output]
    const int32_t* l1b = take_i32(kOutputBuckets * kL1);
    struct TailTables {
        const int16_t* l2w;  // [input][bucket][output]
        const int32_t* l2b;
        const int16_t* l3w;  // [input][bucket]
        const int32_t* l3b;
    };
    auto take_tail = [&] {
        TailTables t;
        t.l2w = take_i16(kL2In * kOutputBuckets * kL2);
        t.l2b = take_i32(kOutputBuckets * kL2);
        t.l3w = take_i16(kL2 * kOutputBuckets);
        t.l3b = take_i32(kOutputBuckets);
        return t;
    };
    TailTables tails[kMaxExperts + 1];
    for (int e = 0; e < net.experts; ++e)
        tails[e] = take_tail();
    const int8_t* gate_w[2] = {nullptr, nullptr};               // [hidden][tail]
    const int32_t* gate_b = nullptr;
    if (net.experts > 1) {
        gate_w[0] = take_i8(kPkHidden * experts);
        gate_w[1] = take_i8(kPkHidden * experts);
        gate_b = take_i32(experts);
    }
    if (net.has_doubt)
        tails[kMaxExperts] = take_tail();
    if (truncated) {
        error = "file too short: need " + std::to_string(at) + " bytes, have " + std::to_string(size);
        return false;
    }

    store_ordered(acc_bias, net.acc_bias, kAcc);
    for (int j = 0; j < kPkHidden; ++j)
        for (int o = 0; o < kHalf; ++o)
            net.pk2w[j / 4][o * 4 + j % 4] = pk2w[j * kHalf + o];
    for (int b = 0; b < kOutputBuckets; ++b) {
        for (int i = 0; i < kAcc; ++i)
            for (int o = 0; o < kL1; ++o)
                net.l1w[b][i / 4][o * 4 + i % 4] = l1w[(i * kOutputBuckets + b) * kL1 + o];
        std::memcpy(net.l1b[b], l1b + b * kL1, sizeof(net.l1b[b]));
    }
    auto lay_tail = [](const TailTables& from, Tail& to) {
        for (int b = 0; b < kOutputBuckets; ++b) {
            for (int i = 0; i < kL2In; ++i)
                for (int o = 0; o < kL2; ++o)
                    to.l2w[b][i / 2][o * 2 + i % 2] = from.l2w[(i * kOutputBuckets + b) * kL2 + o];
            for (int o = 0; o < kL2; ++o)
                to.l3w[b][o] = from.l3w[o * kOutputBuckets + b];
            std::memcpy(to.l2b[b], from.l2b + b * kL2, sizeof(to.l2b[b]));
            to.l3b[b] = from.l3b[b];
        }
    };
    for (int e = 0; e < net.experts; ++e)
        lay_tail(tails[e], net.tail[e]);
    if (net.has_doubt)
        lay_tail(tails[kMaxExperts], net.doubt_tail);
    if (net.experts > 1) {
        for (int e = 0; e < net.experts; ++e) {
            net.gate_b[e] = gate_b[e];
            for (int side = 0; side < 2; ++side)
                for (int j = 0; j < kPkHidden; ++j)
                    net.gate_w[side][e][j] = gate_w[side][j * net.experts + e];
        }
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
    }
    auto tail_fits = [&](const Tail& tail) {
        for (int b = 0; b < kOutputBuckets; ++b) {
            int64_t l3_sum = 0;
            for (int o = 0; o < kL2; ++o) {
                int64_t sum = 0;
                for (int p = 0; p < kL2In / 2; ++p)
                    sum += magnitude(tail.l2w[b][p][o * 2]) + magnitude(tail.l2w[b][p][o * 2 + 1]);
                if (magnitude(tail.l2b[b][o]) + kL2ActMax * sum > kLimit) {
                    error = "l2 weights can overflow int32";
                    return false;
                }
                l3_sum += magnitude(tail.l3w[b][o]);
            }
            if (magnitude(tail.l3b[b]) + kL2ActMax * l3_sum > kLimit) {
                error = "l3 weights can overflow int32";
                return false;
            }
        }
        return true;
    };
    for (int e = 0; e < net.experts; ++e)
        if (!tail_fits(net.tail[e]))
            return false;
    if (net.has_doubt && !tail_fits(net.doubt_tail))
        return false;

    auto add_bias = [](int8_t* rows, std::size_t weights) {
        for (std::size_t i = 0; i < weights; ++i)
            rows[i] = static_cast<int8_t>(rows[i] + kRowBias);
    };
    add_bias(kps, kps_weights);
    add_bias(threats, threat_weights);
    net.kps = kps;
    net.threats = threats;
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
    return net;
}

std::unique_ptr<Network> load_embedded_network(std::string& error) {
    const std::size_t size = static_cast<std::size_t>(g_embedded_nnue_end - g_embedded_nnue_data);
    auto net = std::make_unique<Network>();
    net->storage = allocate_aligned(size);
    std::memcpy(net->storage.get(), g_embedded_nnue_data, size);
    if (!parse_network(net->storage.get(), size, *net, error))
        return nullptr;
    return net;
}

void activate_network(std::unique_ptr<Network> loaded) {
    loaded->generation = g_next_generation++;
    g_network = std::move(loaded);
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

// Asks for every cache line of [address, address + bytes): into the first
// cache with Locality 3, only as far as the second with 2.
template <int Locality = 3>
inline void prefetch_bytes(const void* address, std::size_t bytes) {
#if defined(__GNUC__) || defined(__clang__)
    const char* p = static_cast<const char*>(address);
    for (std::size_t offset = 0; offset < bytes; offset += 64)
        __builtin_prefetch(p + offset, 0, Locality);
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
    int bucket;    // bucket of the piece-square block
    int key;       // bucket * 2 + mirrored: the refresh-cache slot
    int own_zone;  // pawn encoder: 0 with the (mirrored) own king on files e-f, 1 on g-h
    bool mirrored;
};

inline View make_view(int perspective, const std::array<uint64_t, 12>& pieces) {
    const int king = lsb(pieces[perspective == white ? K : k]);
    const bool their_queen = pieces[perspective == white ? q : Q] != 0;
    View view;
    view.mirrored = (king & 7) < 4;
    view.orient = (perspective == white ? 56 : 0) ^ (view.mirrored ? 7 : 0);
    const int oriented = king ^ view.orient;
    // Oriented king square folded onto files e..h: rank * 4 + file - 4.
    view.bucket = kKingBucket[static_cast<std::size_t>((oriented >> 3) * 4 + (oriented & 7) - 4)] +
                  (their_queen ? kKingBuckets : 0);
    view.key = view.bucket * 2 + (view.mirrored ? 1 : 0);
    view.own_zone = ((oriented & 7) - 4) / 2;
    return view;
}

inline int their_zone(const View& view, int their_king) {
    return kPkTheirZoneOfFile[static_cast<std::size_t>((their_king ^ view.orient) & 7)];
}

// Piece placement and, for every piece, which others it attacks or defends;
// sliders stop at the first piece. Kings are neither attackers nor victims. A
// pair whose attack is mutual is kept in one direction only:
//   - a pawn and the bishop or queen diagonally in front of it: the slider's;
//   - a queen and the bishop or rook on a shared line: the queen's;
//   - two pieces of one type: white's, or for one colour the one from the lower
//     square to the higher.
// Pawns attacking pawns are the pawn encoder's business.
void compute_features(const thrawn::Position* pos, NnueFeatures& f) {
    f.pieces = pos->piece_bitboards;
    f.board = pos->mailbox;
    f.targets.fill(0);

    const uint64_t pawns = f.pieces[P] | f.pieces[p];
    const uint64_t knights = f.pieces[N] | f.pieces[n];
    const uint64_t bishops = f.pieces[B] | f.pieces[b];
    const uint64_t rooks = f.pieces[R] | f.pieces[r];
    const uint64_t queens = f.pieces[Q] | f.pieces[q];
    const uint64_t occ = pawns | knights | bishops | rooks | queens | f.pieces[K] | f.pieces[k];

    // Few pawns attack a knight or a rook: find those from the victims' side.
    const uint64_t pawn_victims = knights | rooks;
    const uint64_t left = pawn_victims & ~kFileA;
    const uint64_t right = pawn_victims & ~kFileH;
    for (uint64_t bb = f.pieces[P] & ((left << 7) | (right << 9)); bb; bb &= bb - 1) {
        const int square = lsb(bb);
        f.targets[static_cast<std::size_t>(square)] = thrawn::Position::pawn_attacks[white][square] & pawn_victims;
    }
    for (uint64_t bb = f.pieces[p] & ((left >> 9) | (right >> 7)); bb; bb &= bb - 1) {
        const int square = lsb(bb);
        f.targets[static_cast<std::size_t>(square)] = thrawn::Position::pawn_attacks[black][square] & pawn_victims;
    }

    // `others`: victims of other types; `type`: this type, white's first.
    auto record = [&](int type, uint64_t others, auto&& attacks) {
        const uint64_t white_ones = f.pieces[type];
        const uint64_t black_ones = f.pieces[type + 6];
        for (uint64_t bb = white_ones; bb; bb &= bb - 1) {
            const int square = lsb(bb);
            const uint64_t higher = ~1ULL << square;
            f.targets[static_cast<std::size_t>(square)] = attacks(square) & (others | black_ones | (white_ones & higher));
        }
        for (uint64_t bb = black_ones; bb; bb &= bb - 1) {
            const int square = lsb(bb);
            const uint64_t higher = ~1ULL << square;
            f.targets[static_cast<std::size_t>(square)] = attacks(square) & (others | (black_ones & higher));
        }
    };
    record(N, pawns | bishops | rooks | queens, [&](int square) { return pos->knight_attacks[square]; });
    record(B, pawns | knights | rooks, [&](int square) { return get_bishop_attacks(pos, square, occ); });
    record(R, pawns | knights | bishops, [&](int square) { return get_rook_attacks(pos, square, occ); });
    record(Q, pawns | knights | bishops | rooks, [&](int square) { return get_queen_attacks(pos, square, occ); });
}

// ---------------------------------------------------------------------------
// Numbering of the threat inputs
// ---------------------------------------------------------------------------

// The pairs of squares one kind of piece attacks on an empty board are
// numbered by the attacker's square and then the victim's; `base` places those
// of each attacker and victim, as one perspective sees them, in the block.
struct ThreatTable {
    enum Kind { OwnPawn, TheirPawn, Knight, Bishop, Rook, Queen, KnightUp, BishopUp, RookUp, QueenUp, KindCount };

    struct Rule {
        int32_t base = -1;
        uint8_t kind = 0;
        uint8_t swap = 0;  // the victim is the one the input counts as the attacker
        uint8_t sort = 0;  // the lower square comes first
    };

    Rule rule[2][12][12];  // [perspective][attacker][victim]
    uint64_t attacks[KindCount][64];
    uint16_t first[KindCount][64];

    int index(int perspective, int orient, int attacker, int from, int victim, int to) const {
        const Rule& r = rule[perspective][attacker][victim];
        const int a = from ^ orient;
        const int b = to ^ orient;
        const int exchange = -static_cast<int>(r.swap | (r.sort & static_cast<int>(a > b)));
        const int low = a ^ ((a ^ b) & exchange);
        const int high = a ^ b ^ low;
        return r.base + first[r.kind][low] + count_bits(attacks[r.kind][low] & ((1ULL << high) - 1));
    }

    ThreatTable();
};

ThreatTable::ThreatTable() {
    // Oriented squares: a1 = 0, own pieces move up.
    auto reach = [](int square, const int (*steps)[2], int count, int limit) {
        uint64_t result = 0;
        for (int i = 0; i < count; ++i) {
            int file = square & 7;
            int rank = square >> 3;
            for (int n = 0; n < limit; ++n) {
                file += steps[i][0];
                rank += steps[i][1];
                if (file < 0 || file > 7 || rank < 0 || rank > 7)
                    break;
                result |= 1ULL << (rank * 8 + file);
            }
        }
        return result;
    };
    static constexpr int kKnightSteps[8][2] = {{1, 2}, {2, 1}, {2, -1}, {1, -2}, {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2}};
    static constexpr int kDiagonals[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
    static constexpr int kLines[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    static constexpr int kUpward[2][2] = {{-1, 1}, {1, 1}};
    static constexpr int kDownward[2][2] = {{-1, -1}, {1, -1}};

    int count[KindCount];
    for (int kind = 0; kind < KindCount; ++kind) {
        count[kind] = 0;
        for (int square = 0; square < 64; ++square) {
            const bool pawn_rank = square >= 8 && square < 56;
            uint64_t bb = 0;
            switch (kind) {
            case OwnPawn: bb = pawn_rank ? reach(square, kUpward, 2, 1) : 0; break;
            case TheirPawn: bb = pawn_rank ? reach(square, kDownward, 2, 1) : 0; break;
            case Knight: case KnightUp: bb = reach(square, kKnightSteps, 8, 1); break;
            case Bishop: case BishopUp: bb = reach(square, kDiagonals, 4, 7); break;
            case Rook: case RookUp: bb = reach(square, kLines, 4, 7); break;
            default: bb = reach(square, kDiagonals, 4, 7) | reach(square, kLines, 4, 7); break;
            }
            if (kind >= KnightUp)
                bb &= ~1ULL << square;
            attacks[kind][square] = bb;
            first[kind][square] = static_cast<uint16_t>(count[kind]);
            count[kind] += count_bits(bb);
        }
    }

    auto recorded = [](int attacker, int victim) {
        if (attacker == P)
            return victim == N || victim == R;
        return !((attacker == B || attacker == R) && victim == Q);
    };
    int next = 0;
    for (int side = 0; side < 2; ++side)
        for (int attacker = P; attacker <= Q; ++attacker)
            for (int victim_side = 0; victim_side < 2; ++victim_side)
                for (int victim = P; victim <= Q; ++victim) {
                    // Two pieces of one type and opposite colours: the own one attacks.
                    if (!recorded(attacker, victim) || (attacker == victim && side == 1 && victim_side == 0))
                        continue;
                    Rule r;
                    r.base = next;
                    r.sort = attacker == victim && side == victim_side;
                    r.kind = static_cast<uint8_t>(attacker == P ? OwnPawn + side : Knight + (attacker - N) + (r.sort ? KnightUp - Knight : 0));
                    next += count[r.kind];
                    for (int perspective = 0; perspective < 2; ++perspective) {
                        const int a = attacker + 6 * (side ^ perspective);
                        const int v = victim + 6 * (victim_side ^ perspective);
                        rule[perspective][a][v] = r;
                        if (attacker == victim && side != victim_side) {
                            r.swap = 1;
                            rule[perspective][v][a] = r;
                            r.swap = 0;
                        }
                    }
                }
    if (next != kThreatInputs)
        std::abort();
}

const ThreatTable kThreats;

// Output bucket of a position with `side_to_move` to play.
inline int output_bucket(const NnueFeatures& f, int side_to_move) {
    const int men = count_bits(colour_pieces(f, white) | colour_pieces(f, black));
    const int own_queen = f.pieces[side_to_move == white ? Q : q] != 0;
    const int their_queen = f.pieces[side_to_move == white ? q : Q] != 0;
    return (own_queen * 2 + their_queen) * kMenBuckets + std::clamp((men - 2) / 4, 0, kMenBuckets - 1);
}

// Calls kps/threat/pk once per active input of `perspective`, with the input's
// index inside its block. This is the definition of the feature set; the
// incremental path below reaches the same rows by diffing instead.
template <typename Kps, typename Threat, typename Pk>
void for_each_feature(const NnueFeatures& f, int perspective, Kps&& kps, Threat&& threat, Pk&& pk) {
    const View view = make_view(perspective, f.pieces);

    for (int piece = P; piece <= k; ++piece) {
        const int rel = (piece / 6) != perspective;
        const int type = piece % 6;
        const int plane = view.bucket * kKpsPlane + (rel * 6 + type) * 64;
        for (uint64_t bb = f.pieces[piece]; bb; bb &= bb - 1)
            kps(plane + (lsb(bb) ^ view.orient));
    }
    for (int from = 0; from < 64; ++from) {
        for (uint64_t bb = f.targets[static_cast<std::size_t>(from)]; bb; bb &= bb - 1) {
            const int to = lsb(bb);
            threat(kThreats.index(perspective, view.orient, f.board[static_cast<std::size_t>(from)], from,
                                  f.board[static_cast<std::size_t>(to)], to));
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
// Accumulator kernel: dst = src + added rows - removed rows. Rows are int8,
// the accumulator int16, wrapping.
// ---------------------------------------------------------------------------

template <int Capacity>
struct RowList {
    const int8_t* rows[Capacity + 1];  // one spare slot: push_if always writes
    int count = 0;
    void push(const int8_t* row) { rows[count++] = row; }
    // Branch-free conditional append: which rows change is data the branch
    // predictor cannot learn.
    void push_if(const int8_t* row, bool wanted) {
        rows[count] = row;
        count += wanted;
    }
};

// Rows to add and remove: the piece-square rows, then the threat rows. One piece
// per square bounds the former at 64, 30 pieces that each see at most 8 others
// the latter at 240.
struct Changes {
    RowList<320> add, sub;
    int kps_add = 0;  // how many of the rows are piece-square rows
    int kps_sub = 0;

    // In units of half an accumulator pass.
    int cost(int threat_cost) const {
        return threat_cost * (add.count + sub.count) + (2 - threat_cost) * (kps_add + kps_sub);
    }
    void clear() { add.count = sub.count = kps_add = kps_sub = 0; }
};

// kTileRegs: registers per accumulator tile.
#if defined(USE_AVX512)
using Vec = __m512i;
constexpr int kVecLanes = 32;
constexpr int kTileRegs = 16;
inline Vec vec_load(const int16_t* p) { return _mm512_loadu_si512(p); }
inline void vec_store(int16_t* p, Vec v) { _mm512_storeu_si512(p, v); }
inline Vec vec_add(Vec a, Vec b) { return _mm512_add_epi16(a, b); }
inline Vec vec_interleave_lo(Vec a, Vec b) { return _mm512_unpacklo_epi8(a, b); }
inline Vec vec_interleave_hi(Vec a, Vec b) { return _mm512_unpackhi_epi8(a, b); }
inline Vec vec_set(int v) { return _mm512_set1_epi16(static_cast<short>(v)); }
inline Vec vec_multiply_add(Vec rows, Vec signs) { return _mm512_maddubs_epi16(rows, signs); }
#elif defined(USE_AVX2)
using Vec = __m256i;
constexpr int kVecLanes = 16;
constexpr int kTileRegs = 8;
inline Vec vec_load(const int16_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); }
inline void vec_store(int16_t* p, Vec v) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v); }
inline Vec vec_add(Vec a, Vec b) { return _mm256_add_epi16(a, b); }
inline Vec vec_interleave_lo(Vec a, Vec b) { return _mm256_unpacklo_epi8(a, b); }
inline Vec vec_interleave_hi(Vec a, Vec b) { return _mm256_unpackhi_epi8(a, b); }
inline Vec vec_set(int v) { return _mm256_set1_epi16(static_cast<short>(v)); }
inline Vec vec_multiply_add(Vec rows, Vec signs) { return _mm256_maddubs_epi16(rows, signs); }
#elif defined(USE_NEON)
using Vec = int16x8_t;
constexpr int kVecLanes = 8;
constexpr int kTileRegs = 16;
inline Vec vec_load(const int16_t* p) { return vld1q_s16(p); }
inline void vec_store(int16_t* p, Vec v) { vst1q_s16(p, v); }
inline Vec vec_add_row(Vec a, const int8_t* p) { return vaddw_s8(a, vld1_s8(p)); }
inline Vec vec_sub_row(Vec a, const int8_t* p) { return vsubw_s8(a, vld1_s8(p)); }
#endif

#if defined(USE_AVX2) || defined(USE_AVX512)
// What a row of zeros looks like with the bias.
struct ZeroRow {
    alignas(kAlign) std::array<uint8_t, kAcc> values{};
    constexpr ZeroRow() {
        for (auto& value : values)
            value = kRowBias;
    }
};
constexpr ZeroRow kZeroRow;
#endif

#if defined(CHIMAERA_SIMD)
// Elements [from, to) of dst = src + the added rows - the removed ones.
//
// One tile of the accumulator lives in registers while every row is applied to
// it, so each accumulator element is loaded and stored once however many rows
// change.
void apply_rows(const int16_t* src, int16_t* dst, int from, int to, const int8_t* const* add, int adds,
                const int8_t* const* sub, int subs) {
    constexpr int kTile = kVecLanes * kTileRegs;
    static_assert(kHalf % kTile == 0, "tiles must divide the width of every row");
#if defined(USE_AVX2) || defined(USE_AVX512)
    // Rows are taken in pairs: one added and one removed as long as there are
    // both, where the bias cancels, then two of the kind that is left.
    const int mixed = std::min(adds, subs);
    const int all = std::max(adds, subs);
    const int8_t* const* rest = adds > subs ? add : sub;
    const int sign = adds > subs ? 1 : -1;
    // Low byte: the sign of the first row of a pair. High byte: of the second.
    const Vec one_of_each = vec_set((-1 * 256) | 1);
    const Vec two_alike = vec_set((sign * 256) | (sign & 0xFF));
    const Vec unbias = vec_set(-sign * 2 * kRowBias * ((all - mixed + 1) / 2));
    const int8_t* zero = reinterpret_cast<const int8_t*>(kZeroRow.values.data());
#endif

    for (int offset = from; offset < to; offset += kTile) {
        Vec reg[kTileRegs];
#if defined(USE_AVX2) || defined(USE_AVX512)
        for (int r = 0; r < kTileRegs; ++r)
            reg[r] = vec_add(unbias, vec_load(src + offset + r * kVecLanes));
        auto apply_pair = [&](const int8_t* a, const int8_t* b, Vec signs) {
            for (int r = 0; r < kTileRegs; r += 2) {
                const Vec va = vec_load(reinterpret_cast<const int16_t*>(a + offset + r * kVecLanes));
                const Vec vb = vec_load(reinterpret_cast<const int16_t*>(b + offset + r * kVecLanes));
                reg[r] = vec_add(reg[r], vec_multiply_add(vec_interleave_lo(va, vb), signs));
                reg[r + 1] = vec_add(reg[r + 1], vec_multiply_add(vec_interleave_hi(va, vb), signs));
            }
        };
        for (int i = 0; i < mixed; ++i)
            apply_pair(add[i], sub[i], one_of_each);
        for (int i = mixed; i < all; i += 2)
            apply_pair(rest[i], i + 1 < all ? rest[i + 1] : zero, two_alike);
#else
        for (int r = 0; r < kTileRegs; ++r)
            reg[r] = vec_load(src + offset + r * kVecLanes);
        for (int i = 0; i < adds; ++i)
            for (int r = 0; r < kTileRegs; ++r)
                reg[r] = vec_add_row(reg[r], add[i] + offset + r * kVecLanes);
        for (int i = 0; i < subs; ++i)
            for (int r = 0; r < kTileRegs; ++r)
                reg[r] = vec_sub_row(reg[r], sub[i] + offset + r * kVecLanes);
#endif
        for (int r = 0; r < kTileRegs; ++r)
            vec_store(dst + offset + r * kVecLanes, reg[r]);
    }
}
#else
void apply_rows(const int16_t* src, int16_t* dst, int from, int to, const int8_t* const* add, int adds,
                const int8_t* const* sub, int subs) {
    if (dst != src)
        std::memcpy(dst + from, src + from, static_cast<std::size_t>(to - from) * sizeof(int16_t));
    auto apply = [&](const int8_t* const* rows, int count, int sign) {
        for (int i = 0; i < count; ++i)
            for (int j = from; j < to; ++j)
                dst[j] = static_cast<int16_t>(dst[j] + sign * rows[i][j]);
    };
    apply(add, adds, 1);
    apply(sub, subs, -1);
}
#endif

void apply_changes(const int16_t* src, int16_t* dst, const Changes& changes, int threat_width) {
    apply_rows(src, dst, 0, threat_width, changes.add.rows, changes.add.count, changes.sub.rows, changes.sub.count);
    if (threat_width < kAcc)
        apply_rows(src, dst, threat_width, kAcc, changes.add.rows, changes.kps_add, changes.sub.rows, changes.kps_sub);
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

// Row offset of each piece inside one bucket of the piece-square block, by
// perspective. Index 15 is the empty square (-1 & 15), never used for a row
// that is kept.
struct PlaneTable {
    int kps[2][16];
};

constexpr PlaneTable make_plane_table() {
    PlaneTable table{};
    for (int perspective = 0; perspective < 2; ++perspective)
        for (int piece = 0; piece < 12; ++piece)
            table.kps[perspective][piece] = (((piece / 6) != perspective) * 6 + piece % 6) * 64;
    return table;
}

constexpr PlaneTable kPlane = make_plane_table();

// One threat, whoever looks at it.
struct ThreatEdge {
    int8_t attacker, from, victim, to;  // piece, square, piece, square
};

struct ThreatEdges {
    ThreatEdge edge[256];  // 30 pieces see at most 8 others each
    int count = 0;
    void push(const NnueFeatures& f, int square, uint64_t victims) {
        const int8_t attacker = f.board[static_cast<std::size_t>(square)];
        for (; victims; victims &= victims - 1) {
            const int victim = lsb(victims);
            edge[count++] = {attacker, static_cast<int8_t>(square), f.board[static_cast<std::size_t>(victim)],
                             static_cast<int8_t>(victim)};
        }
    }
};

// What differs between two positions, whoever looks at them. The two need not
// be related by a move: any pair sharing a king bucket and mirror can be
// bridged.
struct Difference {
    const NnueFeatures* from = nullptr;
    const NnueFeatures* to = nullptr;
    uint64_t moved = 0;  // squares whose occupant differs
    ThreatEdges gone, come;
};

void find_difference(const NnueFeatures& from, const NnueFeatures& to, Difference& d) {
    d.from = &from;
    d.to = &to;
    d.gone.count = d.come.count = 0;
    uint64_t moved = 0;
    for (int piece = P; piece <= k; ++piece)
        moved |= from.pieces[piece] ^ to.pieces[piece];
    d.moved = moved;

    // A threat survives only if attacker, victim and the attack are all still
    // there; the pieces at both ends are when neither square has `moved`.
#if defined(USE_AVX512)
    alignas(kAlign) uint64_t gone[64];
    alignas(kAlign) uint64_t come[64];
    uint64_t gone_from = 0;
    uint64_t come_from = 0;
    const __m512i moved_victims = _mm512_set1_epi64(static_cast<long long>(moved));
    for (int i = 0; i < 64; i += 8) {
        const __m512i before = _mm512_load_si512(from.targets.data() + i);
        const __m512i after = _mm512_load_si512(to.targets.data() + i);
        const __m512i unsafe = _mm512_mask_set1_epi64(moved_victims, static_cast<__mmask8>(moved >> i), -1);
        // gone = before & (~after | unsafe), come = after & (~before | unsafe)
        const __m512i g = _mm512_ternarylogic_epi64(before, after, unsafe, 0xB0);
        const __m512i c = _mm512_ternarylogic_epi64(after, before, unsafe, 0xB0);
        _mm512_store_si512(gone + i, g);
        _mm512_store_si512(come + i, c);
        gone_from |= static_cast<uint64_t>(_mm512_test_epi64_mask(g, g)) << i;
        come_from |= static_cast<uint64_t>(_mm512_test_epi64_mask(c, c)) << i;
    }
    for (uint64_t bb = gone_from; bb; bb &= bb - 1)
        d.gone.push(from, lsb(bb), gone[lsb(bb)]);
    for (uint64_t bb = come_from; bb; bb &= bb - 1)
        d.come.push(to, lsb(bb), come[lsb(bb)]);
#else
    const uint64_t occupied = colour_pieces(from, white) | colour_pieces(from, black) |
                              colour_pieces(to, white) | colour_pieces(to, black);
    for (uint64_t bb = occupied; bb; bb &= bb - 1) {
        const int square = lsb(bb);
        const uint64_t before = from.targets[static_cast<std::size_t>(square)];
        const uint64_t after = to.targets[static_cast<std::size_t>(square)];
        const uint64_t unsafe = moved | (0 - ((moved >> square) & 1));
        d.gone.push(from, square, before & (~after | unsafe));
        d.come.push(to, square, after & (~before | unsafe));
    }
#endif
}

// Rows that turn an accumulator for `d.from` into one for `d.to`, both seen
// through `view`. Starts loading the threat rows, so that they arrive together:
// too many for the first cache's queue, so the second cache takes them.
void collect_changes(const Network& net, const View& view, int perspective, const Difference& d, Changes& changes) {
    const int8_t* kps = net.kps + static_cast<std::size_t>(view.bucket * kKpsPlane) * kAcc;
    const int* kps_plane = kPlane.kps[perspective];
    for (uint64_t bb = d.moved; bb; bb &= bb - 1) {
        const int square = lsb(bb);
        const int oriented = square ^ view.orient;
        const int before = d.from->board[static_cast<std::size_t>(square)];
        const int after = d.to->board[static_cast<std::size_t>(square)];
        changes.sub.push_if(kps + (kps_plane[before & 15] + oriented) * kAcc, before >= 0);
        changes.add.push_if(kps + (kps_plane[after & 15] + oriented) * kAcc, after >= 0);
    }

    changes.kps_sub = changes.sub.count;
    changes.kps_add = changes.add.count;

    const std::size_t width = static_cast<std::size_t>(net.threat_width);
    auto push_rows = [&](RowList<320>& list, const ThreatEdges& edges) {
        for (int i = 0; i < edges.count; ++i) {
            const ThreatEdge& e = edges.edge[i];
            const int index = kThreats.index(perspective, view.orient, e.attacker, e.from, e.victim, e.to);
            const int8_t* row = net.threats + static_cast<std::size_t>(index) * width;
            prefetch_bytes<2>(row, width);
            list.push(row);
        }
    };
    push_rows(changes.sub, d.gone);
    push_rows(changes.add, d.come);
}

// Cost of building `f`'s accumulator from the bias, in Changes::cost units.
inline int rebuild_cost(const NnueFeatures& f, int threat_cost) {
    int threats = 0;
    for (const uint64_t targets : f.targets)
        threats += count_bits(targets);
    return 2 * count_bits(colour_pieces(f, white) | colour_pieces(f, black)) + threat_cost * threats;
}

// Where one perspective's accumulator of a ply comes from, and what to change.
struct Update {
    const int16_t* source = nullptr;
    NnueRefreshEntry* entry = nullptr;  // the refresh-cache entry it came from, if it did
    Changes changes;
};

// Prepares one perspective's accumulator for `ply`, whose features must be
// ready. The source is the nearest ancestor already computed for the same king
// bucket and mirror - however many plies back, intermediate plies are never
// touched - and otherwise the refresh-cache entry for that bucket and mirror.
// `d` is reused when it already holds the difference to that source.
void plan_update(thrawn::Position* pos, int ply, int perspective, const Network& net, Difference& d, Update& update) {
    const NnueFeatures& to = pos->nnue_stack[static_cast<std::size_t>(ply)].features;
    const View view = make_view(perspective, to.pieces);

    const NnueFeatures* from = nullptr;
    for (int i = ply - 1; i >= 0; --i) {
        const NnueState& ancestor = pos->nnue_stack[static_cast<std::size_t>(i)];
        const int holder = ancestor.acc_ply[perspective];
        if (holder < 0)
            continue;
        if (make_view(perspective, ancestor.features.pieces).key == view.key) {
            update.source = pos->nnue_stack[static_cast<std::size_t>(holder)].acc[perspective].data();
            from = &ancestor.features;
        }
        break;
    }

    if (from == nullptr) {
        NnueRefreshEntry& entry = pos->nnue_stack.refresh_cache().entries[perspective][static_cast<std::size_t>(view.key)];
        if (entry.generation != net.generation) {
            // An unused entry is the accumulator of the empty board.
            std::memcpy(entry.acc.data(), net.acc_bias, sizeof(entry.acc));
            entry.features = kNoFeatures;
            entry.generation = net.generation;
        }
        update.entry = &entry;
        update.source = entry.acc.data();
        from = &entry.features;
    }

    if (d.from != from)
        find_difference(*from, to, d);
    collect_changes(net, view, perspective, d, update.changes);

    // Few updates change so much that the empty board might be nearer.
    const int threat_cost = net.threat_width == kAcc ? 2 : 1;
    if (update.changes.cost(threat_cost) > 32 && update.changes.cost(threat_cost) > rebuild_cost(to, threat_cost)) {
        update.changes.clear();
        find_difference(kNoFeatures, to, d);
        collect_changes(net, view, perspective, d, update.changes);
        update.source = net.acc_bias;
    }
}

// Materializes the accumulators `ply` does not have yet. Both are planned
// before either is computed, so the rows of the second load during the first.
void update_accumulators(thrawn::Position* pos, int ply, const Network& net) {
    NnueState& state = pos->nnue_stack[static_cast<std::size_t>(ply)];
    if (state.acc_ply[white] >= 0 && state.acc_ply[black] >= 0)
        return;

    Difference difference;
    Update update[2];
    for (int perspective = white; perspective <= black; ++perspective)
        if (state.acc_ply[perspective] < 0)
            plan_update(pos, ply, perspective, net, difference, update[perspective]);
    for (int perspective = white; perspective <= black; ++perspective) {
        if (state.acc_ply[perspective] >= 0)
            continue;
        int16_t* dst = state.acc[perspective].data();
        apply_changes(update[perspective].source, dst, update[perspective].changes, net.threat_width);
        state.acc_ply[perspective] = static_cast<int8_t>(ply);
        if (NnueRefreshEntry* entry = update[perspective].entry) {
            std::memcpy(entry->acc.data(), dst, sizeof(entry->acc));
            entry->features = state.features;
        }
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
inline uint32_t load_chunk(const uint8_t* bytes, std::size_t chunk) {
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
    alignas(kAlign) int16_t narrow[kHalf];
    for (int i = 0; i < kHalf; ++i)
        narrow[i] = static_cast<int16_t>(
            std::clamp<int32_t>((sum[i] + (1 << (kPkOutShift - 1))) >> kPkOutShift, INT16_MIN, INT16_MAX));
    store_ordered(narrow, gate, kHalf);
}

// What one perspective's pawns add to the gate of each tail, as the side to
// move and as the other side.
void tail_gates(const Network& net, const uint8_t* s, std::array<std::array<int32_t, kMaxExperts>, 2>& gates) {
    for (int side = 0; side < 2; ++side)
        for (int e = 0; e < net.experts; ++e) {
            int32_t sum = 0;
            for (int j = 0; j < kPkHidden; ++j)
                sum += s[j] * net.gate_w[side][e][j];
            gates[static_cast<std::size_t>(side)][static_cast<std::size_t>(e)] = sum;
        }
}

void compute_gate(const Network& net, const NnueFeatures& f, int perspective, NnuePkEntry& entry) {
    alignas(kAlign) uint8_t s[kPkHidden];
    encoder_hidden(net, f, perspective, s);
    if (net.experts > 1)
        tail_gates(net, s, entry.gates);

    alignas(kAlign) int32_t sum[kHalf];
#if defined(CHIMAERA_SIMD)
    // A tile of outputs stays in registers while every chunk of hidden units is
    // applied to it. Chunks whose four units are all inactive are skipped.
    constexpr int kRegs = kSumLanes == 8 ? 8 : 16;
    constexpr int kTile = kRegs * kSumLanes;
    static_assert(kHalf % kTile == 0, "tiles must divide the encoder's output");
    for (int base = 0; base < kHalf; base += kTile) {
        Sum reg[kRegs];
        for (int r = 0; r < kRegs; ++r)
            reg[r] = sum_load(net.pk2b + base + r * kSumLanes);
        for (std::size_t chunk = 0; chunk < kPkChunks; ++chunk) {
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
    encoder_narrow(sum, entry.embedding.data());
}

// What the encoder's output depends on besides the pawns.
inline uint32_t encoder_context(const NnueFeatures& f, int perspective) {
    const View view = make_view(perspective, f.pieces);
    return static_cast<uint32_t>(view.own_zone) |
           static_cast<uint32_t>(their_zone(view, king_square(f, perspective ^ 1))) << 1 |
           static_cast<uint32_t>(view.mirrored) << 3 |
           static_cast<uint32_t>(perspective) << 4;
}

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

// The encoder's output for one perspective, from the cache when this pawn
// structure and king-zone context has been seen. The returned entry is only
// valid until the next call with the same cache.
const NnuePkEntry& cached_gate(NnuePkCache& cache, const Network& net, const NnueFeatures& f, int perspective) {
    const uint64_t white_pawns = f.pieces[P];
    const uint64_t black_pawns = f.pieces[p];
    const uint32_t context = encoder_context(f, perspective);
    NnuePkEntry& entry = encoder_slot(cache, f, context);

    ++cache.probes;
    if (entry.generation != net.generation || entry.white_pawns != white_pawns ||
        entry.black_pawns != black_pawns || entry.context != context) {
        ++cache.misses;
        compute_gate(net, f, perspective, entry);
        entry.white_pawns = white_pawns;
        entry.black_pawns = black_pawns;
        entry.context = context;
        entry.generation = net.generation;
    }
    return entry;
}

// ---------------------------------------------------------------------------
// Forward pass
// ---------------------------------------------------------------------------

struct Trace {
    int bucket = 0;
    std::array<uint8_t, kAcc> x{};
    std::array<int32_t, kL1> l1{};
    std::array<int32_t, kMaxExperts> tails{};
    std::array<int32_t, kMaxExperts> gates{};
    int64_t out = 0;  // on the scale kOutOne, or kMixOne with several tails
    int cp = 0;
    int doubt = 0;
};

// out[i] = (clamp(acc[i], 0, 255) * clamp(acc[i + 512] + gate[i], 0, 255) + 256) >> 9
//
// The rounding is that of a high-half multiply on factors scaled by 64:
// (64 a * g + 2^14) >> 15. The vector versions clamp only the first factor on both sides: a negative
// second factor makes the product negative and the unsigned narrowing at the
// end takes it to 0, which is what clamping it first would have given.
void pairwise(const int16_t* acc, const int16_t* gate, uint8_t* out) {
#if defined(USE_AVX512)
    const __m512i zero = _mm512_setzero_si512();
    const __m512i one = _mm512_set1_epi16(kActOne);
    for (int i = 0; i < kHalf; i += 64) {
        __m512i a0 = _mm512_loadu_si512(acc + i);
        __m512i a1 = _mm512_loadu_si512(acc + i + 32);
        __m512i g0 = _mm512_adds_epi16(_mm512_loadu_si512(acc + kHalf + i), _mm512_loadu_si512(gate + i));
        __m512i g1 = _mm512_adds_epi16(_mm512_loadu_si512(acc + kHalf + i + 32), _mm512_loadu_si512(gate + i + 32));
        a0 = _mm512_slli_epi16(_mm512_max_epi16(_mm512_min_epi16(a0, one), zero), 15 - kPairShift);
        a1 = _mm512_slli_epi16(_mm512_max_epi16(_mm512_min_epi16(a1, one), zero), 15 - kPairShift);
        const __m512i p0 = _mm512_mulhrs_epi16(a0, _mm512_min_epi16(g0, one));
        const __m512i p1 = _mm512_mulhrs_epi16(a1, _mm512_min_epi16(g1, one));
        _mm512_storeu_si512(out + i, _mm512_packus_epi16(p0, p1));
    }
#elif defined(USE_AVX2)
    const __m256i zero = _mm256_setzero_si256();
    const __m256i one = _mm256_set1_epi16(kActOne);
    for (int i = 0; i < kHalf; i += 32) {
        __m256i a0 = vec_load(acc + i);
        __m256i a1 = vec_load(acc + i + 16);
        const __m256i g0 = _mm256_adds_epi16(vec_load(acc + kHalf + i), vec_load(gate + i));
        const __m256i g1 = _mm256_adds_epi16(vec_load(acc + kHalf + i + 16), vec_load(gate + i + 16));
        a0 = _mm256_slli_epi16(_mm256_max_epi16(_mm256_min_epi16(a0, one), zero), 15 - kPairShift);
        a1 = _mm256_slli_epi16(_mm256_max_epi16(_mm256_min_epi16(a1, one), zero), 15 - kPairShift);
        const __m256i p0 = _mm256_mulhrs_epi16(a0, _mm256_min_epi16(g0, one));
        const __m256i p1 = _mm256_mulhrs_epi16(a1, _mm256_min_epi16(g1, one));
        const __m256i packed = _mm256_packus_epi16(p0, p1);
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
        a0 = vshlq_n_s16(vmaxq_s16(vminq_s16(a0, one), zero), 15 - kPairShift);
        a1 = vshlq_n_s16(vmaxq_s16(vminq_s16(a1, one), zero), 15 - kPairShift);
        const int16x8_t p0 = vqrdmulhq_s16(a0, vminq_s16(g0, one));
        const int16x8_t p1 = vqrdmulhq_s16(a1, vminq_s16(g1, one));
        vst1q_u8(out + i, vcombine_u8(vqmovun_s16(p0), vqmovun_s16(p1)));
    }
#else
    for (int i = 0; i < kHalf; ++i) {
        const int a = std::clamp<int>(acc[i], 0, kActOne);
        const int g = std::clamp<int>(acc[kHalf + i] + gate[i], 0, kActOne);
        out[i] = static_cast<uint8_t>((a * g + (1 << (kPairShift - 1))) >> kPairShift);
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

// Indices of the non-zero 4-byte chunks of x, ascending. `out` needs 16
// entries of slack.
int find_nonzero_chunks(const uint8_t* x, uint16_t* out) {
    int n = 0;
#if defined(USE_AVX512)
    __m512i chunk = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    for (int i = 0; i < kAcc; i += 64) {
        const __m512i v = _mm512_loadu_si512(x + i);
        const __mmask16 mask = _mm512_test_epi32_mask(v, v);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + n),
                            _mm512_cvtepi32_epi16(_mm512_maskz_compress_epi32(mask, chunk)));
        n += count_bits(mask);
        chunk = _mm512_add_epi32(chunk, _mm512_set1_epi32(16));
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
    uint16_t chunks[kL1Chunks + 16];
    const std::size_t count = static_cast<std::size_t>(find_nonzero_chunks(x, chunks));
    const int8_t* weights = &net.l1w[bucket][0][0];
    const int32_t* bias = net.l1b[bucket];

#if defined(CHIMAERA_SIMD)
    // Four sets of sums, fed in turn, so that consecutive chunks do not wait for
    // each other.
    constexpr int kRegs = kL1 / kSumLanes;
    constexpr std::size_t kSets = 4;
    Sum sum[kSets][kRegs];
    for (int r = 0; r < kRegs; ++r) {
        sum[0][r] = sum_load(bias + r * kSumLanes);
        for (std::size_t set = 1; set < kSets; ++set)
            sum[set][r] = sum_zero();
    }
    auto step = [&](Sum* into, std::size_t chunk) {
        const Chunk in = chunk_broadcast(load_chunk(x, chunk));
        const int8_t* w = weights + chunk * (kL1 * 4);
        for (int r = 0; r < kRegs; ++r)
            into[r] = dot4_add(into[r], in, w + r * kSumLanes * 4);
    };
    std::size_t i = 0;
    for (; i + kSets <= count; i += kSets)
        for (std::size_t set = 0; set < kSets; ++set)
            step(sum[set], chunks[i + set]);
    for (; i < count; ++i)
        step(sum[0], chunks[i]);
    for (int r = 0; r < kRegs; ++r)
        sum_store(l1 + r * kSumLanes, sum_add(sum_add(sum[0][r], sum[1][r]), sum_add(sum[2][r], sum[3][r])));
#else
    for (int o = 0; o < kL1; ++o)
        l1[o] = bias[o];
    for (std::size_t i = 0; i < count; ++i) {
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
void l2_forward(const Tail& tail, int bucket, const int16_t* y, int32_t* l2) {
    const int32_t* bias = tail.l2b[bucket];
#if defined(USE_AVX512)
    __m512i sum0 = _mm512_loadu_si512(bias);
    __m512i sum1 = _mm512_loadu_si512(bias + 16);
    for (int pair = 0; pair < kL2In / 2; ++pair) {
        int32_t in;
        std::memcpy(&in, y + 2 * pair, sizeof(in));
        const __m512i v = _mm512_set1_epi32(in);
        const int16_t* w = tail.l2w[bucket][pair];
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
        const int16_t* w = tail.l2w[bucket][pair];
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
        const int16_t* w = tail.l2w[bucket][pair];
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
        const int16_t* w = tail.l2w[bucket][pair];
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
int32_t l3_forward(const Tail& tail, int bucket, const int32_t* l2) {
    const int16_t* w = tail.l3w[bucket];
    int32_t out = tail.l3b[bucket];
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

inline int to_centipawns(const Network& net, int64_t out) {
    const int64_t cp = out * net.eval_scale / (net.experts > 1 ? kMixOne : kOutOne);
    return static_cast<int>(std::clamp<int64_t>(cp, -kMaxEval, kMaxEval));
}

inline int to_doubt(int32_t out) {
    return static_cast<int>(std::clamp<int64_t>(static_cast<int64_t>(out) * kDoubtOne / kOutOne, 0, kMaxDoubt));
}

// Everything after the pairwise activation. `x` holds the side to move's half
// first; `gates` weigh the tails if there are several. The error estimate is
// worked out for traces only: nothing in the search uses it.
int forward(const Network& net, int bucket, const uint8_t* x, const int32_t* gates, Trace* trace) {
    alignas(kAlign) int32_t l1[kL1];
    alignas(kAlign) int16_t y[kL2In];
    alignas(kAlign) int32_t l2[kL2];
    l1_forward(net, bucket, x, l1);
    l1_activate(l1, y);

    int64_t out = 0;
    for (int e = 0; e < net.experts; ++e) {
        const int gate = net.experts > 1 ? std::clamp(gates[e], 0, kL1Clamp) : 1;
        if (gate == 0 && trace == nullptr)
            continue;
        l2_forward(net.tail[e], bucket, y, l2);
        const int32_t value = l3_forward(net.tail[e], bucket, l2);
        out += static_cast<int64_t>(value) * gate;
        if (trace != nullptr) {
            trace->tails[static_cast<std::size_t>(e)] = value;
            trace->gates[static_cast<std::size_t>(e)] = gate;
        }
    }

    const int cp = to_centipawns(net, out);
    if (trace != nullptr) {
        std::copy(l1, l1 + kL1, trace->l1.begin());
        trace->bucket = bucket;
        std::copy(x, x + kAcc, trace->x.begin());
        trace->out = out;
        trace->cp = cp;
        if (net.has_doubt) {
            l2_forward(net.doubt_tail, bucket, y, l2);
            trace->doubt = to_doubt(l3_forward(net.doubt_tail, bucket, l2));
        }
    }
    return cp;
}

// ---------------------------------------------------------------------------
// From-scratch scalar reference: nothing incremental, nothing cached, no
// vector code. Used for positions outside the accumulator stack and as the
// yardstick for nnue_verify_position.
// ---------------------------------------------------------------------------

void reference_accumulator(const Network& net, const NnueFeatures& f, int perspective, int16_t* acc) {
    std::memcpy(acc, net.acc_bias, kAcc * sizeof(int16_t));
    auto add = [&](const int8_t* row, int width) {
        for (int i = 0; i < width; ++i)
            acc[stored_at(i)] = static_cast<int16_t>(acc[stored_at(i)] + static_cast<int8_t>(row[i] - kRowBias));
    };
    for_each_feature(
        f, perspective,
        [&](int index) { add(net.kps + static_cast<std::size_t>(index) * kAcc, kAcc); },
        [&](int index) { add(net.threats + static_cast<std::size_t>(index) * net.threat_width, net.threat_width); },
        [](int) {});
}

void reference_gate(const Network& net, const uint8_t* s, int16_t* gate) {
    int32_t sum[kHalf];
    for (int i = 0; i < kHalf; ++i) {
        sum[i] = net.pk2b[i];
        for (int j = 0; j < kPkHidden; ++j)
            sum[i] += s[j] * net.pk2w[j / 4][i * 4 + j % 4];
    }
    encoder_narrow(sum, gate);
}

int32_t reference_tail(const Tail& tail, int bucket, const int32_t* y) {
    int32_t out = tail.l3b[bucket];
    for (int o = 0; o < kL2; ++o) {
        int32_t sum = tail.l2b[bucket][o];
        for (int i = 0; i < kL2In; ++i)
            sum += y[i] * tail.l2w[bucket][i / 2][o * 2 + i % 2];
        out += (std::clamp<int32_t>(sum, 0, kL2Clamp) >> kL2Shift) * tail.l3w[bucket][o];
    }
    return out;
}

void reference_trace(const Network& net, const NnueFeatures& f, int side_to_move, Trace& trace) {
    trace.bucket = output_bucket(f, side_to_move);

    int32_t gates[kMaxExperts] = {};
    for (int e = 0; e < net.experts; ++e)
        gates[e] = net.experts > 1 ? net.gate_b[e] : 1;
    for (int side = 0; side < 2; ++side) {
        const int perspective = side_to_move ^ side;
        int16_t acc[kAcc];
        int16_t gate[kHalf];
        uint8_t s[kPkHidden];
        reference_accumulator(net, f, perspective, acc);
        encoder_hidden(net, f, perspective, s);
        reference_gate(net, s, gate);
        for (int i = 0; i < kHalf; ++i) {
            const int at = stored_at(i);
            const int a = std::clamp<int>(acc[at], 0, kActOne);
            const int g = std::clamp<int>(acc[kHalf + at] + gate[at], 0, kActOne);
            trace.x[static_cast<std::size_t>(side * kHalf + i)] =
                static_cast<uint8_t>((a * g + (1 << (kPairShift - 1))) >> kPairShift);
        }
        if (net.experts > 1)
            for (int e = 0; e < net.experts; ++e)
                for (int j = 0; j < kPkHidden; ++j)
                    gates[e] += s[j] * net.gate_w[side][e][j];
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

    trace.out = 0;
    for (int e = 0; e < net.experts; ++e) {
        const std::size_t at = static_cast<std::size_t>(e);
        trace.gates[at] = std::clamp(gates[e], 0, kL1Clamp);
        trace.tails[at] = reference_tail(net.tail[e], b, y);
        trace.out += static_cast<int64_t>(trace.tails[at]) * trace.gates[at];
    }
    trace.cp = to_centipawns(net, trace.out);
    trace.doubt = net.has_doubt ? to_doubt(reference_tail(net.doubt_tail, b, y)) : 0;
}

// ---------------------------------------------------------------------------
// Evaluation through the accumulator stack
// ---------------------------------------------------------------------------

inline bool has_both_kings(const thrawn::Position* pos) {
    return pos->piece_bitboards[K] != 0 && pos->piece_bitboards[k] != 0;
}

// Starts loading the weight rows of the last move's from and to squares while
// the features are still being worked out. A king move is left out: it may
// change the bucket, and with it every row.
void prefetch_move_rows(const thrawn::Position* pos, const Network& net) {
    const int move = pos->ply > 0 ? pos->undo_stack[pos->ply].move : 0;
    if (move == 0 || get_move_piece(move) % 6 == K)
        return;
    const int piece = get_move_piece(move);
    for (int perspective = white; perspective <= black; ++perspective) {
        const View view = make_view(perspective, pos->piece_bitboards);
        const int8_t* rows = net.kps + static_cast<std::size_t>(view.bucket * kKpsPlane + kPlane.kps[perspective][piece]) * kAcc;
        prefetch_bytes(rows + (get_move_source(move) ^ view.orient) * kAcc, kAcc);
        prefetch_bytes(rows + (get_move_target(move) ^ view.orient) * kAcc, kAcc);
    }
}

// Works out the features of the current ply unless that has been done.
inline NnueState& prepare_features(thrawn::Position* pos, const Network& net) {
    NnueState& state = pos->nnue_stack[static_cast<std::size_t>(pos->ply)];
    if (!state.features_ready) {
        prefetch_move_rows(pos, net);
        compute_features(pos, state.features);
        state.features_ready = true;
    }
    return state;
}

int evaluate_position(thrawn::Position* pos, const Network& net, Trace* trace) {
    if (!has_both_kings(pos))
        return 0;

    const int ply = pos->ply;
    const int side_to_move = pos->colour_to_move;
    if (ply < 0 || ply > MAX_DEPTH) {
        Trace scratch;
        Trace& result = trace != nullptr ? *trace : scratch;
        NnueFeatures features;
        compute_features(pos, features);
        reference_trace(net, features, side_to_move, result);
        return result.cp;
    }

    NnueState& state = prepare_features(pos, net);
    // The encoder cache does not fit in the CPU's caches either: ask for both
    // entries now, so they arrive while the accumulators are brought up to date.
    NnuePkCache& cache = pos->nnue_stack.pk_cache();
    for (int perspective = white; perspective <= black; ++perspective)
        prefetch_bytes(&encoder_slot(cache, state.features, encoder_context(state.features, perspective)),
                       sizeof(NnuePkEntry));
    update_accumulators(pos, ply, net);

    // Each half is activated right after its encoder lookup: the second lookup
    // may reuse the cache slot the first one returned.
    alignas(kAlign) uint8_t x[kAcc];
    int32_t gates[kMaxExperts];
    if (net.experts > 1)
        std::copy(net.gate_b, net.gate_b + net.experts, gates);
    for (int side = 0; side < 2; ++side) {
        const int perspective = side_to_move ^ side;
        const int holder = state.acc_ply[perspective];
        const int16_t* acc = pos->nnue_stack[static_cast<std::size_t>(holder)].acc[perspective].data();
        const NnuePkEntry& encoded = cached_gate(cache, net, state.features, perspective);
        pairwise(acc, encoded.embedding.data(), x + side * kHalf);
        if (net.experts > 1)
            for (int e = 0; e < net.experts; ++e)
                gates[e] += encoded.gates[static_cast<std::size_t>(side)][static_cast<std::size_t>(e)];
    }
    return forward(net, output_bucket(state.features, side_to_move), x, gates, trace);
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
        activate_network(std::move(loaded));
        std::cout << "info string Loaded embedded default NNUE (" << g_embedded_nnue_name << ")";
        if (!requested.empty() && !last_error.empty())
            std::cout << " (EvalFile " << requested << " failed: " << last_error << ")";
        std::cout << "\n";
        return;
    }
    last_error = last_error.empty() ? ("embedded NNUE failed: " + embedded_error)
                                    : (last_error + "; embedded NNUE failed: " + embedded_error);

    g_network.reset();
    std::cout << "info string Failed to load NNUE (" << last_error << ")\n";
}

bool nnue_loaded() {
    return current_network() != nullptr;
}

void nnue_prefetch_eval(thrawn::Position* pos) {
    prefetch_bytes(&pos->nnue_stack.eval_cache().entry(pos->zobristKey), 1);
}

int nnue_evaluate(thrawn::Position* pos) {
    const Network* net = current_network();
    if (net == nullptr)
        return 0;

    const uint64_t key = pos->zobristKey ^ (net->generation * 0x9E3779B97F4A7C15ULL);
    uint64_t& entry = pos->nnue_stack.eval_cache().entry(pos->zobristKey);
    if (((entry ^ key) >> 16) == 0)
        return static_cast<int16_t>(entry & 0xFFFF);

    const int value = evaluate_position(pos, *net, nullptr);
    entry = (key & ~uint64_t{0xFFFF}) | static_cast<uint16_t>(value);
    return value;
}

void nnue_prepare_children(thrawn::Position* pos) {
    const Network* net = current_network();
    if (net != nullptr && has_both_kings(pos) && pos->ply >= 0 && pos->ply <= MAX_DEPTH) {
        prepare_features(pos, *net);
        update_accumulators(pos, pos->ply, *net);
    }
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
    const std::string doubt = net->has_doubt ? " | doubt " + std::to_string(trace.doubt) : "";
    const auto nonzero = std::count_if(trace.x.begin(), trace.x.end(), [](uint8_t v) { return v != 0; });
    return "eval " + std::to_string(trace.cp) + " | out " + std::to_string(trace.out) + doubt +
           " | bucket " + std::to_string(trace.bucket) + " | nnz " + std::to_string(nonzero) +
           " | l1 " + join(trace.l1);
}

std::string nnue_feature_line(const thrawn::Position* pos) {
    if (!has_both_kings(pos))
        return "position needs both kings";

    NnueFeatures features;
    compute_features(pos, features);
    std::string text;
    for (int perspective = white; perspective <= black; ++perspective) {
        std::vector<int> kps, threats, pk;
        for_each_feature(
            features, perspective,
            [&](int index) { kps.push_back(index); },
            [&](int index) { threats.push_back(index); },
            [&](int index) { pk.push_back(index); });
        std::sort(kps.begin(), kps.end());
        std::sort(threats.begin(), threats.end());
        std::sort(pk.begin(), pk.end());
        text += perspective == white ? "w" : " ; b";
        text += " kps=" + join(kps) + " thr=" + join(threats) + " pk=" + join(pk);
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

    NnueFeatures features;
    compute_features(pos, features);
    Trace reference;
    reference_trace(*net, features, pos->colour_to_move, reference);

    const NnueState& state = pos->nnue_stack[static_cast<std::size_t>(pos->ply)];
    std::size_t at = 0;
    if (state.features.pieces != features.pieces || state.features.targets != features.targets ||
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
    if (first_difference(fast.tails, reference.tails, static_cast<std::size_t>(net->experts), at))
        return fail("tail " + std::to_string(at) + " differs: " + std::to_string(fast.tails[at]) + " vs " +
                    std::to_string(reference.tails[at]));
    if (first_difference(fast.gates, reference.gates, static_cast<std::size_t>(net->experts), at))
        return fail("gate of tail " + std::to_string(at) + " differs: " + std::to_string(fast.gates[at]) + " vs " +
                    std::to_string(reference.gates[at]));
    if (fast.out != reference.out || fast.cp != reference.cp || fast.doubt != reference.doubt)
        return fail("output differs: " + std::to_string(fast.out) + " vs " + std::to_string(reference.out));
    return true;
}
