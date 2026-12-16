# AegisCheckers

**AegisCheckers** is a high-performance, zero-dependency English Draughts (8×8 American Checkers) engine and exact endgame solver written from scratch in modern C++17, paired with a browser-based **Play, Analysis & Exact Solver Studio** hosted on GitHub Pages.

Play live in your browser: **[https://rajathgadagkar.github.io/aegis-checkers/](https://rajathgadagkar.github.io/aegis-checkers/)**

## Highlights (`v2.1.0`)

- **Zero External Dependencies**: Pure C++17 engine, built-in C++17 retrograde tablebase generator (`aegis-tbgen`), built-in C++17 self-play + SWA NNUE trainer (`aegis-nnue-trainer`), vanilla JS Web Studio, and Python match harness — compiles with `0` warnings under `-Wall -Wextra -Wpedantic`.
- **Empirically Verified Strength & Speed**: **`+58.5 Elo`** over `v2.0.0` (`+6 =23 -1`, `58.3%` @ `50 ms/move`, `OwnBook=false`) with **`+59.5%` single-threaded NPS speedup** (`1.39M` → **`2.22M nps`**, `467 ms` on 16p d12 `bench`) — **`~+300 Elo` cumulative** above baseline HCE (`+107.5` v1 NNUE, `+133.6` v2.0.0, `+58.5` v2.1.0).
- **Exact Retrograde Endgame Tablebases (2..4-Piece Built-In, 5..6-Piece Generator)**:
  - Ships with a complete, mathematically exact **2..4-piece retrograde WDL database** (`tablebases/aegis-4pc.tb`, `41` slices, **`8,297,088` solved positions**, RLE-compressed to `1.3 MB`) loaded at startup in native builds and directly inside WebAssembly in the browser.
  - Includes a multi-threaded **2..6-piece retrograde generator** (`make tbgen` → `./aegis-tbgen --pieces 5` or `--pieces 6`) for expanding exact perfection even deeper into the endgame.
- **True df-pn Exact Endgame Solver (`solve`)**: Dedicated **Depth-First Proof-Number Search (df-pn, Nagai 2002)** solver anchored by the exact retrograde tablebases (`include/solver.hpp`, `src/solver.cpp`) that mathematically proves **WIN**, **DRAW**, or **LOSS** — including 5+ piece positions beyond the tablebase horizon — and extracts optimal forcing PVs.
- **Blazing 32-Bit Bitboard Core**: Single-instruction diagonal shifts, O(1) `has_captures()` forced-jump detection, 180-degree rotational color symmetry (`flip_bb`), incremental `hash` + `man_hash` + `king_hash`, and **28.3M+ nodes/sec** raw perft throughput verified bit-for-bit against OEIS A005163 through depth 10 (`18,391,564` nodes).
- **Dual Evaluation Backends**:
  - **Lazy Incremental SIMD NNUE Gen 3 (`AEGISCK2`, `networks/aegis-ck-v3.nnue`, `73 KB`)**: L2-resident `(128 -> 256)x2 -> 8` SCReLU quantized `int16`/`int32` dual-perspective neural network with a **per-worker lazy dirty-flag `AccumulatorStack`** and **single-pass fused AVX2 / ARM NEON `sub_add_feature`** updates (`0 cp` bit-exact parity, `+59.5%` NPS), trained with cosine LR + SWA on `223,525` depth-9 self-play positions (`aegis-ck-v2.nnue` teacher + 4-piece TB adjudication). Backward-compatible with `AEGISCK1`.
  - **Tapered Checkers HCE Fallback**: Material, exchange bonus, Piece-Square Tables, back-rank defense patterns (Oreo, Bridge, Fortress), center control, mobility, single-corner trapped-king detection, bitboard runaway-man detection, wing balance, and endgame king-proximity mop-up.
- **Modern Search (`v2.1.0`)**: **Lazy SMP** persistent worker thread pool (`Threads` `1–64`, `~4.0x` scaling) with score+depth thread voting, 4-way 64-byte cache-line-aligned lockless atomic TT, Aspiration Windows, Multi-PV (`1–64`), **Quiescence TT Probing & Storing**, **TT-Score Static Eval Refinement**, **2-Table Correction History** (Man-Structure + King-Structure), **Piece-Type-To + From-To + 1/2-Ply Continuation History**, **Singular Extensions / Double SE / Multi-Cut / Negative SE**, **ProbCut**, **LMR-Depth History Leaf Pruning**, Capture-Cutoff Malus, 1-reply forced-move & promotion extensions, IIR, RFP (`d<=7`), Razoring, LMP (`d<=6`), Futility Pruning, and 1024-scaled fractional LMR.
- **Expanded 3-Move Ballot & Classical Opening Book**: `60+` deep Grandmaster lines (`150+` unique positions) covering all 7 opening moves (`9-13`, `9-14`, `10-14`, `10-15`, `11-15`, `11-16`, `12-16`) — Old Fourteenth, Single Corner, Cross, Switcher, Laird & Lady, Glasgow, Ayrshire Lassie, Defiance, Souter, Whilter, Will o' the Wisp, Alma, Dyke, Double Corner, Second Double Corner, Maid of the Mill, Centre, Fife, Pioneer, Nailor, Crescent Cross, Octopus, Wagram, Waterloo, White Dyke, Denny, Bristol, Paisley, Edinburgh, Dundee, and Kelso — with automatic opening name detection.

## About Solving Checkers

Standard 8×8 English Draughts has roughly $5 \times 10^{20}$ reachable positions and was weakly solved as a **theoretical draw** by Jonathan Schaeffer's Chinook team (2007) using a 10-piece, 39-billion-position endgame database and 18 years of distributed computation.

**AegisCheckers** combines:
1. A **superhuman Alpha-Beta + Lazy SMP + SIMD NNUE search engine** for full-game play and deep analysis;
2. A **complete exact 2..4-piece retrograde WDL tablebase** bundled out of the box (`8,297,088` solved positions, `1.3 MB`) plus a multi-threaded **5..6-piece generator** (`aegis-tbgen`); and
3. An **exact WDL solver (`solve`)** that mathematically proves Win / Draw / Loss for any position within search + tablebase reach.

## Quick Start

### Build with Make
```bash
make                # Build native + LTO aegis-checkers binary
make pgo            # Profile-Guided Optimization build
make test           # Run 74-test unit, perft, TB, SMP & solver suite
make bench          # Run 16-position depth-12 benchmark
make tbgen          # Build multi-threaded 2..6-piece retrograde TB generator
make nnue-trainer   # Build self-play + Adam NNUE trainer
make wasm           # Compile C++17 engine to WebAssembly for docs/
```

### Build with CMake
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

### Generate 5-Piece or 6-Piece Exact Tablebases
```bash
make tbgen
./aegis-tbgen --pieces 5 --threads 8 --out tablebases/aegis-5pc.tb
```
Then load it in the engine with `setoption name TBFile value tablebases/aegis-5pc.tb` (or place it at `tablebases/aegis-5pc.tb` for automatic startup loading).

### Train a Custom NNUE Network
```bash
make nnue-trainer
./aegis-nnue-trainer --games 2000 --depth 7 --epochs 30 --threads 8 --out networks/aegis-ck-v1.nnue
```

## Protocol & Interactive CLI

AegisCheckers implements a clean, non-blocking UCI-style Checkers protocol using standard **PDN FEN** (`B:W21..32:B1..12`) and **PDN move notation** (`11-15`, `11x18x25`):

```text
uci
isready
setoption name Threads value 4
setoption name Hash value 64
position startpos moves 11-15 23-19 8-11
go depth 16
d                  # ASCII board, PDN FEN, static HCE/NNUE eval, opening name, exact TB WDL
tbprobe            # Probe exact retrograde tablebase for current position
solve depth 32     # Run exact WDL proof solver
perft 8            # Exact move-generation node count
bench              # 16-position benchmark
quit
```

### Engine Options

| Option | Type | Default | Range | Description |
| :--- | :---: | :---: | :---: | :--- |
| `Hash` | `spin` | `32` | `1 - 1024` | Lockless 4-way transposition table size in MB |
| `Threads` | `spin` | `1` | `1 - 64` | Number of Lazy SMP search threads |
| `MultiPV` | `spin` | `1` | `1 - 64` | Number of ranked principal variation lines |
| `UseNNUE` | `check` | `true` | `true / false` | Enable `(128 -> 128)x2 -> 8` SIMD SCReLU NNUE (auto-falls back to HCE if missing) |
| `EvalFile` | `string` | `networks/aegis-ck-v3.nnue` | file path | Path to an `AEGISCK2` / `AEGISCK1` quantized NNUE network |
| `OwnBook` | `check` | `true` | `true / false` | Use built-in Grandmaster opening book |
| `BookBestMove` | `check` | `false` | `true / false` | Always play the highest-weight book move |
| `TBFile` | `string` | `tablebases/aegis-4pc.tb` | file path | Path to an `AEGISTB1` compressed retrograde tablebase |
| `FortyMoveRule` | `check` | `true` | `true / false` | Enforce the WCDF 40-move (80-ply) draw rule |
| `MoveOverhead` | `spin` | `25` | `0 - 5000` | Time management safety buffer in milliseconds |

## Development Progression

| Version | Key Additions | Bench (16p d12) | Measured Gain |
| :--- | :--- | :---: | :---: |
| `v1.0.0` (HCE) | 32-bit bitboards, Lazy SMP, 4-way lockless TT, PVS, LMR/RFP/LMP, exact 2..4-piece retrograde TB (`8.3M` pos), tapered HCE | `625,637` (`2.77M nps`) | Baseline |
| `v1.0.0` (NNUE v1) | `AEGISCK1` `(128->128)x2->8` AVX2/NEON SCReLU NNUE (`aegis-ck-v1.nnue`, `37 KB`, `70k` d6 pos) | `676,034` (`2.19M nps`) | **+107.5 Elo** (`+8 =10 -2`, `65.0%`) |
| `v2.0.0` | **df-pn Exact Endgame Solver**, **Singular Extensions / Multi-Cut / Negative SE**, **ProbCut**, **1/2-Ply ContHist**, **LMR-Depth Pruning**, **60+ line 3-Move Ballot Book**, & **`AEGISCK2` 256-Neuron SWA NNUE** (`aegis-ck-v2.nnue`, `73 KB`, `245k` d8 pos) | `881,540` (`4,744` TB hits, `1.39M nps`) | **+133.6 Elo** (`+12 =17 -1`, `68.3%`) |
| `v2.1.0` | **Lazy Incremental AVX2/NEON NNUE Accumulator Stack** (`+59.5%` NPS, 64-byte aligned fused `sub_add_feature`), **Quiescence TT**, **TT-Score Eval Refinement**, **King-Structure CorrHist**, **Piece-Type-To History**, `MAX_MOVES=64`, & **NNUE Gen 3** (`aegis-ck-v3.nnue`, `223k` d9 pos) | `1,037,454` (`467 ms`, `2.22M nps`) | **+58.5 Elo** (`+6 =23 -1`, `58.3%`) |

## Verification & Benchmarks

### Perft Suite (Standard English Draughts / OEIS A005163)
Move generation (including mandatory jumps, multi-jumps, crowning-ends-turn, and king 4-jump diamond loops) is verified on every CI run across Ubuntu, macOS, Windows, ASan+UBSan, and TSan:

| Depth | Exact Nodes | Status |
| :---: | ---: | :---: |
| 1 | `7` | Verified |
| 2 | `49` | Verified |
| 3 | `302` | Verified |
| 4 | `1,469` | Verified |
| 5 | `7,361` | Verified |
| 6 | `36,768` | Verified |
| 7 | `179,740` | Verified |
| 8 | `845,931` | Verified |
| 9 | `3,963,680` | Verified |
| 10 | `18,391,564` | Verified |

### Built-In 2..4-Piece Retrograde Tablebase Statistics

| Database | Slices | Solved Positions | Wins | Draws | Losses | Compressed Size |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: |
| `tablebases/aegis-4pc.tb` | `41` | `8,297,088` | `2,675,270` | `3,617,021` | `2,004,797` | `1.3 MB` |

### Head-to-Head Match Testing
```bash
python3 scripts/match.py ./aegis-checkers-old ./aegis-checkers-new --games 40 --movetime 50
```

## Web Playground, Analysis & Exact Solver Studio

The `docs/` directory hosts a zero-dependency GitHub Pages Checkers Studio powered directly by the real C++17 **AegisCheckers** engine compiled to WebAssembly (`make wasm`, `-O3 -msimd128`), with both **`aegis-ck-v1.nnue`** and the full **`8.3M`-position `aegis-4pc.tb`** running inside a dedicated Web Worker:

- **Play Mode**: Play as Black or White (or 2-player Pass & Play) with Bullet (`1+0`), Blitz (`3+2`, `5+0`), Rapid (`10+5`), and Unlimited clocks, 5 strength presets (`Casual` through `Aegis Max`), forced-jump visual highlighting, opening name detector, Undo, Flip, Resign, 4 board themes (`Walnut`, `Emerald`, `Slate`, `Midnight`), and toggleable PDN square numbering (`1–32`).
- **Analysis & Full-Game Review**: Multi-PV (`1 / 2 / 3` lines) with clickable variations and layered SVG board arrows, live evaluation bar & SVG eval graph, and one-click **Review Game** computing Black & White Accuracy % and move quality badges (`★`, `?!`, `?`, `??`).
- **Exact Endgame Solver**: One-click mathematical WDL proof solver (`PROVEN WIN` / `PROVEN DRAW` / `PROVEN LOSS`) with classic endgame presets (`2K vs 1K`, `3K vs 1K`, `1K vs 1K`, `4-Jump Diamond`) and custom PDN FEN loading.

## Releases

Pre-built binaries for **7 targets** (`windows-x86_64-avx2`, `windows-x86_64-portable`, `macos-arm64`, `macos-x86_64`, `linux-x86_64-avx2`, `linux-x86_64-portable`, `linux-arm64`) — each bundled with `aegis-checkers`, `aegis-tbgen`, `networks/aegis-ck-v1.nnue`, `tablebases/aegis-4pc.tb`, and `SHA256SUMS.txt` — are published automatically via GitHub Actions on every version tag (`v*`).

## License

GNU General Public License v3.0 (GPLv3) — see [LICENSE](LICENSE) for full details.
