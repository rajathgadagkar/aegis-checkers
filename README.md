<div align="center">

<img src="docs/assets/aegischeckers-mark.svg" alt="AegisCheckers crowned obsidian checker emblem" width="176" />

# AegisCheckers

### A high-performance, from-scratch C++17 English Draughts engine, exact endgame solver &amp; in-browser Studio

`v2.4.0` &middot; `~+386 Elo vs HCE` &middot; `8.3M Exact TB` &middot; `df-pn Solver` &middot; `Pure C++17` &middot; `WASM SIMD128 Studio` &middot; `GPLv3`

<br>

**[▶ Launch Live Web Studio](https://rajathgadagkar.github.io/aegis-checkers/)** &nbsp;&middot;&nbsp; **[Overview](#what-is-aegischeckers)** &nbsp;&middot;&nbsp; **[Highlights](#highlights-v240)** &nbsp;&middot;&nbsp; **[Quick Start](#quick-start)** &nbsp;&middot;&nbsp; **[Architecture](#engine-architecture)** &nbsp;&middot;&nbsp; **[Options](#engine-options)** &nbsp;&middot;&nbsp; **[Progression](#development-progression)**

[![C++17](https://img.shields.io/badge/C%2B%2B-17-8b6b35?style=flat-square)](https://isocpp.org/)
[![NNUE](https://img.shields.io/badge/NNUE-Gen_5-9b762f?style=flat-square)](#evaluation)
[![WASM](https://img.shields.io/badge/WebAssembly-SIMD128-8b6b35?style=flat-square)](#quick-start)
[![License: GPLv3](https://img.shields.io/badge/License-GPLv3-c49a4a?style=flat-square)](LICENSE)

</div>

---

## What is AegisCheckers?

**AegisCheckers** is an independent, open-source **English Draughts (8&times;8 American Checkers)** engine and exact endgame solver written completely from scratch in modern **C++17** &mdash; with zero external libraries or third-party engine code. Engineered for maximum playing strength, speed, and mathematical endgame exactness, it is designed to be fast, self-contained, and easy for anyone to play, study, or build on.

Whether you want to challenge a Grandmaster-strength checkers AI, analyze a game, or mathematically solve endgame studies, there are two easy ways to use it:

- **Play, analyze, or solve right in your browser:** Open the **[AegisCheckers Web Studio](https://rajathgadagkar.github.io/aegis-checkers/)** to play against the real C++17 engine (compiled to **WebAssembly SIMD128** with **NNUE Gen 4** and the full **8.3M-position 4-piece exact retrograde tablebase**), explore Multi-PV variations with layered board arrows, run a one-click Full-Game Review, or run the **df-pn Exact Endgame Solver** &mdash; no download required.
- **Run natively or integrate via CLI / UCI-style protocol:** Build the native binary (or download a prebuilt release for Linux, macOS, or Windows) to run multi-threaded Lazy SMP analysis, generate **5-piece or 6-piece** exact retrograde tablebases (`aegis-tbgen`), train custom NNUE networks (`aegis-nnue-trainer`), or script head-to-head matches.

### How it plays so strongly

Every strong draughts engine combines three pillars &mdash; **Search**, **Evaluation**, and **Exact Endgame Knowledge**:

1. **Deep, selective search (`2.1M+ nps` single-threaded, `452k` depth-12 bench nodes, `~4.0x` Lazy SMP scaling):** Built on a 32-bit bitboard core (`28.3M+ nps` raw perft), AegisCheckers reaches **18&ndash;22+ ply (31+ selective ply)** in under a second using Verification-Guarded Null-Move Pruning, Singular Extensions, Multi-Cut, O(1)-prefiltered ProbCut, Quiescence TT, 3-table (Man + King + PrevMove) Correction History, King-Aware Capture History, and Piece-Type-Aware 1/2-ply Continuation History.
2. **Lazy incremental SIMD neural network (NNUE):** Evaluates positions with a compact, L2-resident `(128 -> 256)x2 -> 8` SCReLU neural network (`aegis-ck-v5.nnue`, `73 KB`, warm-start fine-tuned on `710k` depth-12 positions) using a **zero-copy null-move lazy accumulator stack**, **fused single-capture `sub_add_sub_feature`**, and **4-accumulator AVX2 / ARM NEON / WASM SIMD128 `screlu_dot_dual`** &mdash; with an automatic tapered Handcrafted Evaluation (HCE) fallback.
3. **Exact retrograde tablebases &amp; df-pn solver:** Ships out of the box with a complete, mathematically exact **2&ndash;4-piece retrograde WDL database** (`8,297,088` solved positions, RLE-compressed to `1.3 MB`) paired with a **Depth-First Proof-Number Search (`df-pn`)** solver and **TB Fighting Draw / Swindle Mode**.

Every search optimization and NNUE generation is validated head-to-head against its predecessor with the paired-colour gauntlet (`scripts/strength_lab.py`) and backed by an automated suite of **80 unit, perft, rules, tablebase, Lazy SMP, lazy-NNUE parity, and df-pn solver tests** across Linux, macOS, Windows, ASan+UBSan, and TSan.

> [!TIP]
> **New here?** Click **[Launch Live Web Studio](https://rajathgadagkar.github.io/aegis-checkers/)** to play or solve endgames instantly in your browser, or jump to **[Quick Start](#quick-start)** to build the native binary in one command.

---

## Highlights (`v2.4.0`)

| Area | Specification &amp; Verified Metrics |
| :--- | :--- |
| **Verified Strength** | **`+16.0 Elo`** over `v2.3.0` (`+14 =131 -7`, `52.3%`, `93.7% LOS` over 152 games @ `40`/`100 ms`, `OwnBook=false`) &middot; **`+34.9 Elo`** in `v2.3.0` &middot; **`+34.9 Elo`** in `v2.2.0` &middot; **`+58.5 Elo`** in `v2.1.0` &middot; **`+133.6 Elo`** in `v2.0.0` &middot; **`+107.5 Elo`** in `v1.0.0` NNUE &mdash; **`~+386 Elo` cumulative** above baseline HCE |
| **Throughput** | **`452,514` nodes** on 16-pos depth-12 `bench` (**`-3.7%` nodes**, **`+36.5%` TB hits** at `2,626`, `~2.1M nps`) &middot; **Native WASM SIMD128** (`<wasm_simd128.h>`) in-browser NNUE &middot; **`~4.0x` Lazy SMP scaling** &middot; **`28.3M+ nps`** raw bitboard perft |
| **Evaluation** | **Lazy Incremental SIMD NNUE Gen 4** (`AEGISCK2`, `(128 -> 256)x2 -> 8` SCReLU, `73 KB`, AdamW + cosine LR + SWA on `200,274` depth-11 self-play positions) with **zero-copy null-move accumulator passthrough**, **fused single-capture `sub_add_sub_feature`**, and **4-acc AVX2 / ARM NEON / WASM SIMD128 `screlu_dot_dual`** (`0 cp` parity) |
| **Exact Tablebases &amp; Solver** | Built-in **2..4-piece exact retrograde WDL database** (`tablebases/aegis-4pc.tb`, `41` slices, **`8,297,088` positions**, `1.3 MB`) with **TB Fighting Draw &amp; Swindle Mode** + multi-threaded **2..6-piece generator** (`aegis-tbgen`) + **Nagai df-pn Exact Endgame Solver** (`solve`) |
| **Search** | Persistent Lazy SMP thread pool (`Threads` `1–64`), 4-way 64-byte lockless atomic TT, Verification-Guarded NMP, **O(1)-prefiltered ProbCut**, **TT-Tactical LMR**, **LMR-Depth Futility Pruning**, **Deeper/Shallower LMR Re-Search**, **King-Aware Capture History**, **Piece-Type-Aware 1/2-Ply ContHist**, **3-Table (Man + King + PrevMove) CorrHist**, Singular Extensions / Multi-Cut / Negative SE, Quiescence TT, NodeTM, and Multi-PV (`1–64`) |
| **Opening Book &amp; Zero Deps** | **`60+` Grandmaster 3-Move Ballot &amp; Classical lines** (`150+` unique positions across all 7 opening moves) with opening name detector &middot; Pure C++17 + vanilla JS/WASM Web Studio, compiles with `0` warnings under `-Wall -Wextra -Wpedantic` (`80/80` tests passing) |

---

## Quick Start

### Build with Make
```bash
make                # Build native optimized binary (./aegis-checkers)
make pgo            # Profile-Guided Optimization build
make test           # Run 80-test unit, perft, rules, TB, NNUE parity & df-pn suite
make bench          # Run 16-position depth-12 benchmark
make wasm           # Compile C++17 engine to WebAssembly for docs/
```

### Build with CMake
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

### Tablebase Generator &amp; NNUE Trainer
```bash
make tbgen          # Build multi-threaded 2..6-piece retrograde TB generator
./aegis-tbgen --pieces 5 --threads 8 --out tablebases/aegis-5pc.tb

make nnue-trainer   # Build self-play + cosine-LR + SWA NNUE trainer
./aegis-nnue-trainer --selfplay-net networks/aegis-ck-v5.nnue --games 2500 --depth 9 --epochs 25 --threads 8 --seed 20261220 --out networks/aegis-ck-v6.nnue
```

The CMake build also creates the `aegis-nnue-trainer` target. Self-play uses a deterministic seed for each game and merges samples in game-index order, so worker scheduling does not change the corpus for the same seed and engine build. Reuse a seed to reproduce a batch; choose a different `--seed` when appending a new batch.

> [!NOTE]
> Prebuilt binaries for **7 platforms** (Windows AVX2/portable, macOS ARM64/x86_64, Linux AVX2/portable/ARM64) — each bundled with `aegis-checkers`, `aegis-tbgen`, `networks/aegis-ck-v3.nnue`, `tablebases/aegis-4pc.tb`, and `SHA256SUMS.txt` — are available on the **[GitHub Releases](https://github.com/rajathgadagkar/aegis-checkers/releases)** page.

---

## About Solving Checkers

Standard 8&times;8 English Draughts has roughly $5 \times 10^{20}$ reachable positions and was weakly solved as a **theoretical draw** by Jonathan Schaeffer's Chinook team (2007) using a 10-piece, 39-billion-position endgame database and 18 years of distributed computation.

**AegisCheckers** brings together all three components of a championship solver in a zero-dependency package:
1. A **superhuman Alpha-Beta + Lazy SMP + Lazy SIMD NNUE search engine** for full-game play and deep Multi-PV analysis;
2. A **complete exact 2..4-piece retrograde WDL database** bundled out of the box (`8,297,088` solved positions, `1.3 MB`) plus a multi-threaded **5..6-piece retrograde generator** (`aegis-tbgen`); and
3. A **Nagai df-pn (Depth-First Proof-Number Search) exact solver** (`solve`) anchored by the retrograde database that mathematically proves **WIN**, **DRAW**, or **LOSS** on 5+ piece endgames and forcing tactical studies.

---

## Engine Architecture

### Board Representation &amp; Move Generation
- **32-Bit Bitboard Representation**: `bp`, `wp`, and `kings` (`uint32_t` each) mapping directly to standard PDN squares `1..32`, with a pre-reserved dynamically growing undo history for allocation-free normal `make_move` / `unmake_move` paths and safe long games.
- **Single-Instruction Parallel Shifts**: Exact even/odd row masks (`shift_dl`, `shift_dr`, `shift_ul`, `shift_ur`) for `O(1)` forced-capture detection (`has_captures`) and branchless quiet move generation.
- **Exact 180&deg; Color Symmetry**: Bit-reversal `flip_bb` maps any White-to-move position to an equivalent Black-to-move position, halving tablebase storage and guaranteeing exact color symmetry in evaluation and NNUE.
- **Full WCDF English Draughts Rules**: Mandatory captures, complete multi-jump chains, crowning-immediately-ends-turn, king 4-jump diamond loops returning to the starting square, 3-fold repetition, and configurable 40-move (80-ply) draw rule.
- **Incremental SplitMix64 Zobrist Hashing**: Maintains `hash`, `man_hash`, and `king_hash` incrementally on every move.

### Search &amp; Exact Solver
- **Lazy SMP &amp; Lockless Atomic TT**: Persistent worker thread pool (`Threads` `1–64`) with diversified helper depth schedules and score+depth thread voting over a **4-way, 16-byte, 64-byte cache-line-aligned** XOR-verified lockless atomic Transposition Table with hardware prefetching and 5-bit generation aging.
- **Selectivity, Extensions &amp; Pruning**:
  - **Singular Extensions (`depth >= 6`)**, **Double Singular Extensions (`+2` ply)**, **Singular Multi-Cut**, and **Negative Singular Extensions (`-1` ply)**
  - **ProbCut (`depth >= 5`)** shallow tactical verification on captures and promotions
  - **1-Reply Forced-Move Extensions (`+1` ply)** &amp; **Promotion Extensions (`+1` ply)**
  - **Quiescence Search** resolving all mandatory capture chains with **Quiescence TT probing/storing** (protected by a depth-0 replacement guard) and **exact TB probing**
  - **TT-Score Static Eval Refinement**, **Reverse Futility Pruning (`d <= 7`)**, **Razoring (`d <= 2`)**, **Internal Iterative Reductions (`d >= 4`)**, **Late Move Pruning (`d <= 6`)**, **Futility Pruning (`d <= 4`)**, **LMR-Depth History Leaf Pruning**, and **1024-Scaled Fractional LMR**
- **Move Ordering &amp; History**: TT move &rarr; Multi-jump Captures &rarr; Promotions &rarr; Killers &rarr; Countermoves &rarr; Gravity-updated **From-To + Piece-Type-To + 1/2-Ply Continuation History** with capture-cutoff malus, plus **2-Table Correction History** (Man-Structure + King-Structure).
- **df-pn Exact Solver (`include/solver.hpp`, `src/solver.cpp`)**: Dual-pass Nagai Depth-First Proof-Number Search with dedicated proof/disproof transposition table anchored by the retrograde TB oracle, proving `WIN` ($\phi = 0$), `LOSS` ($\delta = 0$ for opponent win), or `DRAW` (both sides disproved).

### Evaluation
- **Lazy Incremental SIMD NNUE (`AEGISCK2`, default when `networks/aegis-ck-v3.nnue` is present)**:
  - Dual-perspective `(128 -> 256)x2 -> 8` quantized `int16`/`int32` (`QA=255, QB=64`) SCReLU architecture (`73 KB`) with 8 material-phase output buckets and backward-compatible `AEGISCK1` (`128`-neuron) loading.
  - **Per-worker lazy dirty-flag `AccumulatorStack`** records `O(1)` move deltas and only materializes accumulators on evaluated nodes via **single-pass fused AVX2 / ARM NEON `sub_add_feature`** (`+59.5%` NPS, `0 cp` bit-exact parity).
  - Built-in multi-threaded C++17 trainer (`tools/nnue_trainer.cpp`) supporting teacher-network self-play bootstrapping, 4-piece TB adjudication, leak-free 5% game-level validation split, cosine LR annealing, and Stochastic Weight Averaging (SWA).
- **Handcrafted Evaluation (Automatic Fallback)**: Tapered 24-phase checkers evaluation with material, exchange bonus, Piece-Square Tables, back-rank guards (Oreo, Bridge, Fortress), inner/outer center control, mobility, single-corner trapped-king detection, bitboard runaway-man detection, wing balance, and endgame king-proximity mop-up.

### Opening Book &amp; Endgame Tablebases
- **Opening Book (`src/book.cpp`)**: Built-in `60+` deep Grandmaster 3-Move Ballot &amp; Classical lines (`150+` unique positions) spanning all 7 legal opening moves (`9-13`, `9-14`, `10-14`, `10-15`, `11-15`, `11-16`, `12-16`) with quality-filtered weighted sampling and live opening name detection.
- **Retrograde Endgame Tablebases (`src/tb.cpp`, `tools/tb_gen.cpp`)**: Exact fixed-point retrograde solver decomposing positions into conjugate `(bk, bm, wk, wm)` slices via combinatorial ranking/unranking, compressed with byte-level RLE (`AEGISTB1`). Auto-loads `tablebases/aegis-6pc.tb` &rarr; `5pc` &rarr; `4pc` (bundled `1.3 MB`, `8,297,088` positions), falling back to instant in-memory 2..3-piece generation (`~15 ms`) if no file is present.

---

## Engine Options

AegisCheckers implements a non-blocking, dedicated-thread UCI-style Checkers protocol using standard **PDN FEN** (`B:W21..32:B1..12`) and **PDN move notation** (`11-15`, `11x18x25`), plus interactive CLI commands `d`, `tbprobe`, `solve`, `perft <depth>`, and `bench`.

| Option | Type | Default | Range | Description |
| :--- | :---: | :---: | :---: | :--- |
| `Hash` | `spin` | `32` | `1 - 1024` | Lockless 4-way transposition table size in MB |
| `Threads` | `spin` | `1` | `1 - 64` | Number of Lazy SMP search threads |
| `MultiPV` | `spin` | `1` | `1 - 64` | Number of ranked principal variation lines |
| `UseNNUE` | `check` | `true` | `true / false` | Enable `(128 -> 256)x2 -> 8` lazy SIMD SCReLU NNUE (auto-falls back to HCE if missing) |
| `UseNullMovePruning` | `check` | `false` | `true / false` | Enable experimental null-move pruning; disabled by default due to draughts tempo/zugzwang risk |
| `EvalFile` | `string` | `networks/aegis-ck-v5.nnue` | file path | Path to an `AEGISCK2` / `AEGISCK1` quantized NNUE network |
| `OwnBook` | `check` | `true` | `true / false` | Use built-in Grandmaster 3-move ballot &amp; classical opening book |
| `BookBestMove` | `check` | `false` | `true / false` | Always play the highest-weight book move |
| `TBFile` | `string` | `tablebases/aegis-4pc.tb` | file path | Path to an `AEGISTB1` compressed retrograde tablebase |
| `FortyMoveRule` | `check` | `true` | `true / false` | Enforce the WCDF 40-move (80-ply) draw rule |
| `MoveOverhead` | `spin` | `25` | `0 - 5000` | Time management safety buffer in milliseconds |

---

## Verification, Testing &amp; Training

### Perft Suite (Standard English Draughts / OEIS A005163)
Move generation is verified bit-for-bit on every CI run across Ubuntu, macOS, Windows, ASan+UBSan, and TSan:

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

### Reproducible Paired-Colour Strength Lab

Build each engine revision in its own checkout, then run the candidate as engine A and the incumbent as engine B. Pass each checkout as its engine's working directory so relative NNUE and tablebase files are loaded from the matching revision:

```bash
python3 scripts/strength_lab.py ./build-strength-lab/aegis-checkers ./build-strength-lab/aegis-checkers \
  --cwd-a "$PWD" --cwd-b "$PWD/../aegis-checkers-v2.4.0" \
  --pairs 30 --movetime-ms 100 --seed 20261220 \
  --output results/v2.5-vs-v2.4.jsonl \
  --summary results/v2.5-vs-v2.4-summary.json
```

For a release-quality reference run, prefer a fixed node budget and pass `--require-clean`. The runner records each checkout's Git commit, branch/tag description and clean/dirty state, the resolved executable path and SHA-256, plus Python and host runtime details. The standalone JSON summary embeds the same run metadata as the JSONL log. `--require-clean` aborts before games if either checkout is not a readable, clean Git worktree.

The first engine (candidate A) is also the referee and must implement the diagnostic `fen` and `validate` commands. The validator reports how many replayed PDN moves were actually applied, so an illegal or unparsed move cannot pass merely because the side-to-move alternates. The second engine may be an older UCI-compatible release without these diagnostics; its moves are replayed and validated by A.

Before a match, the runner preflights every distinct opening selected for that run. To check the **entire** book-derived suite without playing any games, run:

```bash
python3 scripts/strength_lab.py ./build-strength-lab/aegis-checkers ./build-strength-lab/aegis-checkers \
  --cwd-a "$PWD" --cwd-b "$PWD" \
  --opening-suite book --validate-openings-only
```

The book source currently contains 60 `add_line` definitions and yields 236 distinct complete even-ply prefixes before legality validation. The validation-only command checks all of them against the current candidate referee and reports every invalid prefix in one run. CI runs this full integration check on Ubuntu, macOS, and Windows.

Each opening is played twice with colours reversed. The runner records every game, checks every replayed move through the referee, handles no-legal-move losses, threefold repetition and the 80-quiet-ply draw rule, and writes JSONL game records plus a JSON summary. Engine response timeouts are treated as forfeits. Use `--nodes 50000` instead of `--movetime-ms 100` for node-limited experiments.

For position-level search diagnosis, add `--trace-search` to a run. Each game record then includes the FEN and PDN prefix before each searched move, the engine to move, the chosen move, all completed iterative-deepening root scores/PVs, and that search's aggregate counters. This is opt-in because traced JSONL files can be substantially larger than ordinary match logs.

Triage the resulting log with:

```bash
python3 scripts/analyse_search_failures.py results/search-trace.jsonl \
  --losses-only --top 30 \
  --output results/search-trace-triage.md
```

The report ranks adjacent-position centipawn score changes after normalizing scores to engine A's perspective. This is a screening heuristic, not proof of a blunder: adjacent positions may have been searched by different engine configurations and at different completed depths. Re-analyze both FENs using both configurations with the same node budget before attributing a swing to a search or evaluation defect.

The default `baseline` suite contains 14 curated two-ply lines. `--opening-suite extended` uses 32 curated two-ply lines. For broader opening diversity, `--opening-suite book` extracts every distinct even-ply prefix from the complete lines in `src/book.cpp`. The runner validates every selected book prefix through the candidate referee before the first game begins. It uses a seeded shuffle without replacement per round and logs the selected suite and the distinct-opening count:

```bash
python3 scripts/strength_lab.py ./build-strength-lab/aegis-checkers ./build-strength-lab/aegis-checkers \
  --cwd-a "$PWD" --cwd-b "$PWD/../aegis-checkers-v2.4.0" \
  --label-a "main-$(git rev-parse --short HEAD)" --label-b "v2.4.0" \
  --opening-suite book --pairs 100 --movetime-ms 100 --seed 20261222 \
  --output results/main-vs-v2.4.0-book.jsonl \
  --summary results/main-vs-v2.4.0-book-summary.json
```

The report's Elo conversion is a descriptive score transformation. Opening-group intervals and approximate likelihood of superiority remain exploratory diagnostics, not calibrated engine Elo confidence intervals; do not use them alone as release-strength claims.

### Run and verify on macOS

From the repository root on Apple Silicon (including M1) or Intel macOS:

```bash
git pull --ff-only origin main
xcode-select -p >/dev/null 2>&1 || xcode-select --install
# Install CMake only if it is not already available:
brew install cmake
cmake -S . -B build-strength-lab -DCMAKE_BUILD_TYPE=Release
cmake --build build-strength-lab --parallel
python3 -m unittest discover -s tests -p "test_*.py" -v
ctest --test-dir build-strength-lab --output-on-failure
```

For a short end-to-end smoke test (same binary on both sides):

```bash
python3 scripts/strength_lab.py ./build-strength-lab/aegis-checkers ./build-strength-lab/aegis-checkers \
  --cwd-a "$PWD" --cwd-b "$PWD" --pairs 1 --max-plies 8 --movetime-ms 5 \
  --timeout 30 --output results/strength-lab-smoke.jsonl \
  --summary results/strength-lab-smoke-summary.json
```

For a genuine comparison against the `v2.4.0` incumbent, create a separate worktree and build it too:

```bash
git fetch origin --tags
git worktree add ../aegis-checkers-v2.4.0 v2.4.0
cmake -S ../aegis-checkers-v2.4.0 -B ../aegis-checkers-v2.4.0/build-strength-lab -DCMAKE_BUILD_TYPE=Release
cmake --build ../aegis-checkers-v2.4.0/build-strength-lab --parallel
python3 scripts/strength_lab.py ./build-strength-lab/aegis-checkers ./build-strength-lab/aegis-checkers \
  --cwd-a "$PWD" --cwd-b "$PWD/../aegis-checkers-v2.4.0" \
  --label-a "main-$(git rev-parse --short HEAD)" --label-b "v2.4.0" \
  --opening-suite book --pairs 236 --nodes 50000 --seed 20261230 \
  --opt-a UseNullMovePruning=false --require-clean \
  --output results/main-vs-v2.4.0-book-50k.jsonl \
  --summary results/main-vs-v2.4.0-book-50k-summary.json
```

The same relative binary path is intentional: `--cwd-a` and `--cwd-b` make it resolve inside each checkout, with that revision's own `networks/` and `tablebases/` assets. The canonical baseline above covers all 236 book-derived opening prefixes (472 games). For a quicker smoke comparison, use 30 paired match sets (60 games). The default `baseline` suite contains 14 distinct opening lines. Use `--opening-suite extended` to select the 32-line suite (14 baseline + 18 additional two-ply ballot positions):

```bash
python3 scripts/strength_lab.py ./build-strength-lab/aegis-checkers ./build-strength-lab/aegis-checkers \
  --cwd-a "$PWD" --cwd-b "$PWD/../aegis-checkers-v2.4.0" \
  --label-a "main-$(git rev-parse --short HEAD)" --label-b "v2.4.0" \
  --opening-suite extended --pairs 66 --movetime-ms 100 --seed 20261221 \
  --output results/main-vs-v2.4.0-extended.jsonl \
  --summary results/main-vs-v2.4.0-extended-summary.json
```

Every opening prefix is replayed by the current candidate referee before the tournament proceeds; an invalid prefix aborts the run rather than silently introducing a malformed starting position. The selected suite and available distinct-opening count are saved in the run metadata.

The report includes the candidate's overall game score and Elo conversion. The opening-group confidence interval and approximate likelihood of superiority are exploratory diagnostics computed after grouping repeated match sets by distinct opening line. They are **not a calibrated engine Elo confidence interval** and should not be used as a release-strength claim; draw-heavy checkers results and a small curated opening sample require a larger, independently validated gauntlet.

The legacy `scripts/match.py` and `scripts/pmatch.py` runners remain available for older workflows.

For search profiling, each completed UCI `go` emits an `info string searchstats` record. It reports TT probe/hit/cutoff rates, TT move ordering, move-index beta cutoffs, searched versus generated moves, LMR re-searches, and pruning counts. `scripts/strength_lab.py` captures these records and aggregates them per engine in a `search_telemetry` JSONL record and the summary JSON. Engines without this optional record remain supported.

---

## Web Playground, Analysis &amp; Exact Solver Studio (`v2.4.0`)

The `docs/` directory hosts a zero-dependency GitHub Pages Checkers Studio powered directly by the real C++17 **AegisCheckers `v2.4.0` + `aegis-ck-v5.nnue` + `aegis-4pc.tb`** engine compiled to WebAssembly with **native `<wasm_simd128.h>` NNUE kernels** (`make wasm`, `-O3 -msimd128`), running inside a dedicated Web Worker:

- **Play Mode**: Play as Black or White (or 2-player Pass &amp; Play) with Bullet (`1+0`), Blitz (`3+2`, `5+0`), Rapid (`10+5`), and Unlimited clocks, 5 strength presets (`Casual` through `Aegis Max`), forced-jump visual highlighting, opening name detector, Undo, Flip, Resign, 4 board themes (`Walnut`, `Emerald`, `Slate`, `Midnight`), and toggleable PDN square numbering (`1–32`).
- **Analysis &amp; Full-Game Review**: Live **Multi-PV (`1` / `2` / `3` lines)** with clickable variations and layered SVG board arrows, smooth evaluation bar &amp; SVG eval graph, exact `TB WIN` / `TB DRAW` / `TB LOSS` badges, and one-click **Review Game** computing Black &amp; White Accuracy % and move quality badges (`★`, `?!`, `?`, `??`).
- **df-pn Exact Endgame Solver**: One-click mathematical WDL proof solver (`PROVEN WIN` / `PROVEN DRAW` / `PROVEN LOSS`) anchored by the `8.3M`-position 4-piece retrograde database, with classic endgame studies (`5pc 3K vs 1K1M`, `First Position`, `2K vs 1K`, `1K vs 1K`, `4-Jump Diamond`) and custom PDN FEN loading.

---

## Development Progression

Every major search, speed, and NNUE milestone is measured head-to-head against its immediate predecessor with opening book disabled:

| Version | Key Additions | Bench (16p d12) | Measured Gain |
| :--- | :--- | :---: | :---: |
| `v1.0.0` (HCE) | 32-bit bitboards, Lazy SMP, 4-way lockless atomic TT, PVS, LMR/RFP/LMP, exact 2..4-piece retrograde TB (`8.3M` pos), tapered HCE | `625,637` (`2.77M nps`) | Baseline |
| `v1.0.0` (NNUE v1) | `AEGISCK1` `(128->128)x2->8` AVX2/NEON SCReLU NNUE (`aegis-ck-v1.nnue`, `37 KB`, `70k` d6 pos) | `676,034` (`2.19M nps`) | **+107.5 Elo** (`+8 =10 -2`, `65.0%`) |
| `v2.0.0` | **df-pn Exact Endgame Solver**, **Singular Extensions / Double SE / Multi-Cut / Negative SE**, **ProbCut**, **1/2-Ply ContHist**, **LMR-Depth Pruning**, **60+ line 3-Move Ballot Book**, &amp; **`AEGISCK2` 256-Neuron SWA NNUE** (`aegis-ck-v2.nnue`, `73 KB`, `245k` d8 pos) | `881,540` (`4,744` TB hits, `1.39M nps`) | **+133.6 Elo** (`+12 =17 -1`, `68.3%`) |
| `v2.1.0` | **Lazy Incremental AVX2/NEON NNUE Accumulator Stack** (`+59.5%` NPS, 64-byte aligned fused `sub_add_feature`), **Quiescence TT** + depth-0 replacement guard, **TT-Score Eval Refinement**, **King-Structure CorrHist**, **Piece-Type-To History**, `MAX_MOVES=64`, &amp; **NNUE Gen 3** (`aegis-ck-v3.nnue`, `223k` d9 pos) | `1,037,454` (`467 ms`, `2.22M nps`) | **+58.5 Elo** (`+6 =23 -1`, `58.3%`) |
| `v2.2.0` | **Zero-Copy `emplace_quiet`**, **2x-Unrolled 64-Byte AVX2/NEON NNUE**, **Verification-Guarded NMP** (`-54.7%` nodes, `2.16x` faster bench), **`opp_worsening` RFP/LMR**, **NodeTM**, **TB Fighting Draw / Swindle Mode**, &amp; **AdamW SWA NNUE Gen 4** (`aegis-ck-v4.nnue`, `200k` d11 pos) | `469,769` (`216 ms`, `2.17M nps`) | **+34.9 Elo** (`+5 =34 -1`, `55.0%`) |
| `v2.3.0` | **Native WASM SIMD128 NNUE**, **Zero-Copy Null-Move Accumulator**, **Fused Single-Capture `sub_add_sub_feature`**, **4-Acc `screlu_dot_dual`**, **O(1) ProbCut Pre-Filter**, **King-Aware Capture History**, **Piece-Type-Aware 1/2-Ply ContHist**, **3-Table (Man+King+PrevMove) CorrHist**, **TT-Tactical LMR**, **LMR Futility**, &amp; **Deeper/Shallower Re-Search** | `452,514` (`2,626` TB hits, `2.1M nps`) | **+34.9 Elo** (`+7 =30 -3`, `55.0%`) |
| `v2.4.0` | **NNUE Gen 5 (`aegis-ck-v5.nnue`)** warm-start fine-tuned on **710,266 depth-12 self-play positions** (9,600 games, Val MSE `0.00717 → 0.00526`), **Dataset Persistence &amp; Warm-Start Trainer (`--save-data`/`--load-data`/`--init`/`--seed`)**, &amp; **Parallel 4-Ply Opening Match Runner (`scripts/pmatch.py`)** | `378,952` (`186 ms`, `2,836` TB hits, `-16.3%` nodes) | **+16.0 Elo** (`+14 =131 -7`, `93.7% LOS`, `n=152`) |

---

## Roadmap

- [x] `v1.0.0`: 32-bit bitboards (OEIS A005163 perft 1–10 verified), Lazy SMP, 4-way lockless atomic TT, exact 2..4-piece retrograde WDL tablebases (`8.3M` positions) + 5..6-piece generator, `AEGISCK1` SIMD NNUE, and WebAssembly Play &amp; Analysis Studio
- [x] `v2.0.0`: True **df-pn Exact Endgame Solver**, Singular Extensions / Multi-Cut / Negative SE, ProbCut, 1/2-ply ContHist, LMR-depth pruning, 60+ line 3-Move Ballot book, and `AEGISCK2` 256-neuron SWA NNUE (`+133.6 Elo`)
- [x] `v2.1.0`: **Lazy Incremental AVX2/NEON NNUE Accumulator Stack** (`+59.5%` NPS), Quiescence TT, TT-score eval refinement, King-Structure CorrHist, Piece-Type-To History, and depth-9 NNUE Gen 3 (`+58.5 Elo`)
- [x] `v2.2.0`: Zero-copy `emplace_quiet`, 2x-unrolled 64-byte SIMD NNUE, Verification-Guarded NMP (`2.16x` faster bench), `opp_worsening` RFP/LMR, NodeTM, TB Fighting Draw / Swindle Mode, and depth-11 AdamW SWA NNUE Gen 4 (`+34.9 Elo`)
- [x] `v2.3.0`: Native WASM SIMD128 NNUE, zero-copy null-move accumulator, fused single-capture SIMD, O(1) ProbCut pre-filter, king-aware capture history, piece-type-aware ContHist, 3-table CorrHist, TT-tactical LMR, LMR futility, and deeper/shallower re-search (`+34.9 Elo`)
- [x] `v2.4.0`: NNUE Gen 5 (`aegis-ck-v5.nnue`) warm-start fine-tuned on 710k depth-12 self-play positions (`+16.0 Elo`, `-16.3%` bench nodes), dataset persistence &amp; warm-start trainer, and parallel 4-ply match runner
- [ ] Memory-mapped streaming `AEGISTB2` 6–8 piece WDL tablebase support &amp; pre-computed 5-piece release asset
- [ ] SPSA search parameter tuning &amp; multi-million-position deeper self-play NNUE (`aegis-ck-v5.nnue`)

---

## Acknowledgments &amp; Credits

- **Jonathan Schaeffer &amp; the Chinook Team**: Pioneering work on retrograde endgame databases, proof-number search, and weakly solving 8&times;8 English Draughts.
- **Ayumu Nagai**: Depth-First Proof-Number Search (`df-pn`) algorithm forming the core of `src/solver.cpp`.
- **Martin Fierz (CheckerBoard / Cake) &amp; Ed Gilbert (KingsRow)**: Classic English Draughts bitboard representations, PDN standards, and open draughts research.
- **AegisChess**: Sister project ([rajathgadagkar/aegis-chess](https://github.com/rajathgadagkar/aegis-chess)) sharing the same zero-dependency C++17 engineering philosophy and WebAssembly Studio design.

---

## License

GNU General Public License v3.0 (GPLv3) &mdash; see [LICENSE](LICENSE) for full details.
