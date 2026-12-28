# Wing Veil v4.0.0

Veil is an offline UCI chess engine with **7,146,845 learned coefficients**. It uses a single evaluation network, a transformer for move ordering and a search that adjusts how deeply it rechecks promising moves.

[Windows x64 ZIP](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v4.0.0/Veil-Windows-x64.zip) · [Linux x64 archive](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v4.0.0/Veil-Linux-x64.tar.gz) · [SHA-256 checksums](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v4.0.0/SHA256SUMS)

## Play

Extract the entire archive and keep the `bin` and `models` directories together. Add the executable to a UCI chess GUI.

| System | UCI program |
|---|---|
| Windows x64 | `bin/veil.exe` |
| Linux x64 | `bin/veil-linux-x64` |

Both builds target x86-64-v3 CPUs with AVX2, BMI2 and FMA. They report `Checkmate Wing Veil` and find [the model](models/runs/veil/play.cmn) relative to the executable. To supply its location explicitly, pass `--model PATH`. The engine runs on the CPU without a network connection, GPU, opening book or external engine.

## Strength

Veil's **local performance estimate is 3,605 Elo** with a 95% interval of **3,593–3,618**. This uses the 1,024-game Seer match only. The estimate is specific to the clock, opponent and machine. Veil has no official CCRL rating from this study.

| Opponent | Games | Wins | Draws | Losses | Veil points | Share | Relative Elo (95% interval) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Seer 2.6.0 | 1,024 | 226 | 658 | 140 | 555 | 54.20% | +29.2 (+16.6 to +41.9) |
| Wild Hunter v3.0.0 | 512 | 73 | 393 | 46 | 269½ | 52.64% | +18.3 (+4.8 to +32.0) |

Both matches used **2.5 seconds per side plus 40 milliseconds per move**, one thread and 32 MiB hash per engine. Twelve games ran concurrently on a Ryzen 9 5900X, with a separate physical core assigned to each game. Pondering was off. The Wing players used `KPK false` and `Move Overhead 10`. Every opening was played twice with colors reversed. Every game counted, with no clock forfeits or retries. All decisive games ended by checkmate.

The first Wild Hunter comparison scored 68/128 for Veil and prompted a fresh 512-game match. Only the fresh result appears in the table. Veil led with both colors and scored 67½, 68½, 67½ and 66 points across the four consecutive sets of 128 games.

The reference is the Seer 2.6.0 64-bit single-CPU entry at **3,576** in the project's 25 December 2026 snapshot of the [CCRL Blitz list](https://computerchess.org.uk/404/rating_list_all.html). The list is updated over time. The interval holds Seer's reference fixed and covers sampling variation across openings. It excludes uncertainty in Seer's own rating and differences between local conditions and CCRL.

[Recalculate the results](veil_scores.py) with `python3 veil_scores.py`. The script starts from the counts of pairs scoring 0, ½, 1, 1½ and 2 points. It resamples whole opening pairs and computes the exact bootstrap distribution by integer convolution. For Veil's fraction of points s, the Elo difference is 400 log10(s / (1 − s)). The script also transforms the 2.5th and 97.5th percentiles. It requires only the Python standard library.

## What changed since Wild Hunter

- The [search](src/veil/search.hpp) uses cutoffs from sibling moves and move history to adjust reductions for late quiet moves. When a reduced search improves on the current bound, Veil can change the depth of the recheck and update move ordering from its result.
- The [evaluator](src/veil/net.hpp) averages the weights of two related continuations before quantization. One focused on competing move continuations. The other used a subset of positions with BT4 labels. A position requires just one evaluation.
- The [transformer](src/veil/prism.hpp) keeps the three-block, 64-channel architecture. Veil halves the 2,048 input weights that feed the two [quiet-move corrections](src/veil/depth13.hpp). This changes their effect before clipping and rounding.

| Component | Coefficients |
|---|---:|
| Evaluator, including all expert rows | 6,943,809 |
| Transformer and forecast outputs | 181,378 |
| Conditional quiet ordering | 20,480 |
| Compiled quiet-move policy | 1,152 |
| Other compiled ordering terms | 26 |
| **Total** | **7,146,845** |

The 28,582,784-byte model has SHA-256 `aaaacb449a854492f21698c9405c87505a8d2b4fd5250eb2afc8071b35ebba87`.

## Build and verify

Use a C++20 GCC toolchain and GNU Make on Linux. The Windows cross-build uses MinGW-w64 with POSIX threads.

```sh
make veil
make check-veil
make veil-linux
make veil-windows
```

Verify the weight sections and compiled policy source with `python3 verify_veil.py`. To test UCI startup, model discovery, the initial position's 197,281 legal move sequences at depth four and a 24,000-node search, supply the engine path.

```sh
python3 verify_veil.py bin/veil-linux-x64
```

On Windows use `py -3 verify_veil.py bin/veil.exe`.

The Linux package also provides `bin/veil-match`. It launches the exact Zen 3 executable used in the matches with the Veil weights. This build requires a compatible Linux runtime and reports its original search name, `Checkmate Wing Keen`. Its SHA-256 is `ebdff33446719a5e477629113cda59ab618ea602b0101b9ece332a9438b37037`. The portable builds have their own executable hashes. Performance under time controls can vary across hardware, compilers and operating systems.

## Data credits

- [Stockfish contributors](https://huggingface.co/datasets/official-stockfish/master-binpacks), public training binpacks under the [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/).
- [Stockfish developers](https://github.com/official-stockfish/Stockfish), offline evaluation, calibration and reference search.
- [Luminex T91](https://huggingface.co/datasets/changcheng967/luminex-t91-training-data), Chang Cheng, position labels and packaging under CC0.
- [Leela Chess Zero contributors](https://lczero.org/), underlying games under the [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/).
- [Lichess evaluations](https://huggingface.co/datasets/Lichess/chess-position-evaluations), public evaluation data under CC0.
- [Vondele's relabeled master binpacks](https://huggingface.co/datasets/vondele/master-binpacks_relabel/tree/5dda733e4253e3081e523f05b8d0509e71283945), additional BT4 evaluation labels.
