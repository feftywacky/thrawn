# Thrawn

Thrawn is a high performance uci-compliant chess engine written in C++.

## Rating
Thrawn's ratings are tracked by [CCRL](https://computerchess.org.uk/ccrl/404/).

| Version | [CCRL Blitz](https://computerchess.org.uk/404/cgi/compare_engines.cgi?family=Thrawn&print=Rating+list&print=Results+table&print=LOS+table&print=Ponder+hit+table&print=Eval+difference+table&print=Comopp+gamenum+table&print=Overlap+table&print=Score+with+common+opponents) | [CCRL 40/15](https://computerchess.org.uk/4040/cgi/compare_engines.cgi?family=Thrawn&print=Rating+list&print=Results+table&print=LOS+table&print=Ponder+hit+table&print=Eval+difference+table&print=Comopp+gamenum+table&print=Overlap+table&print=Score+with+common+opponents) | Eval |
| --- | --- | --- | --- |
| v4.0 | Currently in testing | Currently in testing | [thrawn-nn-3](https://github.com/feftywacky/thrawn-nnue/releases/tag/thrawn-nn-3) |
| v3.3 | 3639 | 3529 | [thrawn-nn-2](https://github.com/feftywacky/thrawn-nnue/releases/tag/thrawn-nn-2) |
| v3.2 | 3592 | 3524 | [thrawn-nn-2](https://github.com/feftywacky/thrawn-nnue/releases/tag/thrawn-nn-2) |
| v3.1 | 3470 | 3396 | [thrawn-nn-2](https://github.com/feftywacky/thrawn-nnue/releases/tag/thrawn-nn-2) |
| v3.0 | 2942 | - | [thrawn-nn-1](https://github.com/feftywacky/thrawn-nnue/releases/tag/thrawn-nn-1) |
| v2.2 | ~2900 | - | Third-party NNUE |
| v2.0 | ~2800 | - | Third-party NNUE |
| v1.1 | 1898 | - | HCE |

## Network
The evaluation is a Chimaera network, version 2: an accumulator 1024 wide over
piece placement and every attack between pieces, gated by a small pawn-structure
encoder, with separate weights for positions with and without queens. It also
estimates its own error. The architecture, the file format and the trainer are in
[thrawn-nnue](https://github.com/feftywacky/thrawn-nnue). The engine loads only
networks in this format; earlier ones belong to the releases above and to earlier
revisions.

## Getting Started
Download from latest release or build from source. Released binaries have the
NNUE network compiled in.

### Build requirements

For a normal native build, install:

- GNU Make
- A C++17 compiler (`g++` or `clang++`)

The default NNUE network is in the repository, so a clone builds as it is.

The Makefile defaults to `g++` unless `CXX` is set. On macOS, install Apple's
command line tools (`xcode-select --install`); they provide `make` and a `g++`
shim for `clang++`, which is enough for the native Apple Silicon build. On
Linux, install your distro's `g++` and `make` packages. On Windows, build
through MSYS2/MinGW-w64 or cross-compile from another system.

The selected CPU target must also match the machine that will run the binary:
`native` auto-detects the current machine, `x86-64-avx2` requires AVX2, and
`x86-64-avx512` requires AVX-512.

```bash
git clone https://github.com/feftywacky/Thrawn.git
cd Thrawn
make                    # native build for the current machine
make pgo                # the same, tuned with a profile of its own bench: about 5% faster
build/thrawn-v4.0-*     # run the produced binary
```

All binaries are written to a `build/` directory at the repo root and named
`thrawn-v<version>-<os>-<simd>[.exe]`.

To clean intermediates (objects), or wipe the whole `build/` directory:
```bash
make clean       # remove .o / .d intermediates
make distclean   # also remove build/
```

### Embedded NNUE network

The default network is compiled directly into the binary (`nn/chimaera-v2-5b-s200.nnue`
is embedded via `.incbin` at `src/nnue_embedded_data.S`). To embed a different
one:

```bash
make NNUE_FILE=/path/to/other.nnue
```

A different net can still be swapped in at runtime without rebuilding, via the
UCI `EvalFile` option.

```
setoption name EvalFile value /path/to/other.nnue
```

### Building a specific target

```bash
# from the repo root
make TARGET=macos   ARCH=native                                          # Apple Silicon (NEON)
make TARGET=windows ARCH=x86-64-avx2   CXX=x86_64-w64-mingw32-g++         # Windows AVX2
make TARGET=windows ARCH=x86-64-avx512 CXX=x86_64-w64-mingw32-g++         # Windows AVX-512
make TARGET=linux   ARCH=x86-64-avx2   CXX=x86_64-unknown-linux-gnu-g++   # Linux AVX2
make TARGET=linux   ARCH=x86-64-avx512 CXX=x86_64-unknown-linux-gnu-g++   # Linux AVX-512
```

### Building all five at once

`make release` cross-builds every target into `build/`. It expects an Apple
Silicon macOS host with the cross toolchains installed via Homebrew:

```bash
brew install mingw-w64                                          # Windows cross compiler
brew install messense/macos-cross-toolchains/x86_64-unknown-linux-gnu   # Linux cross compiler
make release                                                    # from the repo root
```

## Development
`thrawn` below stands for the built binary.

```bash
# self-play training data in viriformat; src/datagen.h lists the modes and options
thrawn datagen selfplay out games.vf nodes 5000 games 1000 seed 1

# check the incremental evaluation against a from-scratch one; FENs on stdin
thrawn nnue verify 3 < fens.txt

# tune the search constants with SPSA; `make clean` again before a normal build
make clean && make TUNE=1 OUTPUT_NAME=thrawn-tune
tools/spsa.py --engine build/thrawn-tune --fastchess /path/to/fastchess \
    --book book.epd --state spsa.json
```

## Testing
Open source CLI tool to run matches between chess engines: https://github.com/Disservin/fastchess
