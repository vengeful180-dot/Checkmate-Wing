# Wild Hunter 2.0

Wild Hunter 2.0 is a CPU chess engine for UCI chess interfaces. It is the player tested under the name **Blaze**. The project release tag is **v6.0.0**. The original Wild Hunter remains available at [v3.0.0](https://github.com/vengeful180-dot/Checkmate-Wing/releases/tag/v3.0.0).

## Play

Extract the complete archive. Keep `bin` and `models` together, then select the executable in a chess GUI.

| System | Download | UCI program |
|---|---|---|
| Windows x64 | [Windows ZIP](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v6.0.0/Wild-Hunter-2.0-Windows-x64.zip) | `bin/wild-hunter-2.exe` |
| Linux x64 | [Linux archive](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v6.0.0/Wild-Hunter-2.0-Linux-x64.tar.gz) | `bin/wild-hunter-2-linux-x64` |

Both portable builds target x86-64-v3 CPUs with AVX2, BMI2 and FMA. They identify as `Checkmate Wing Wild Hunter 2.0`. The [model](models/runs/wild-hunter-2/play.cmn) loads relative to the executable. Use `--model PATH` for an explicit location. Play works offline without Python, a GPU, an opening book or another engine.

The portable defaults match the single-thread tests. Set **Threads** to 1, **Hash** to 64 MiB, **Move Overhead** to 10 ms and **KPK** to false if a GUI overrides them. Both engines had pondering and tablebases disabled. For internet play, allow extra overhead for connection delays.

## Strength

| Opponent | Wild Hunter 2.0 wins | Draws | Losses | Points | Relative Elo | 95% paired interval |
|---|---:|---:|---:|---:|---:|---:|
| Cinder v5.0.0 | 157 | 730 | 137 | 522/1,024 (50.98%) | +6.8 | −4.4 to +18.0 |
| Koivisto 9.0 | 212 | 589 | 223 | 506½/1,024 (49.46%) | −3.7 | −17.7 to +10.2 |

Wild Hunter 2.0 finished ahead of Cinder and behind Koivisto on points. Both intervals include zero. The results leave the strength ordering uncertain. Wild Hunter 2.0 has no official rating from these tests.

Each match used 512 distinct openings played with colors reversed, at **800 ms plus 10 ms per move**. Ten games ran at once on ten different physical cores of a Ryzen 9 5900X. The two sides of each game shared a core. The two matches used separate openings.

- **Cinder** scored 256 points in the first 512 games. Wild Hunter 2.0 then took 266 of the next 512 points. An earlier 128-game development test is excluded.
- **Koivisto** held Wild Hunter 2.0 to 56½ points in the first 128 games. Wild Hunter 2.0 scored 450/896 in the extension. Koivisto ran out of time twice. Both games count. Removing both affected opening pairs gives 503½/1,020 (49.36%) and −4.4 Elo.

The match lengths were extended after the first results became available. Treat the intervals as descriptive. The [score script](wild_hunter_2_scores.py) recomputes both stages, totals and the timeout check from aggregate counts with Python's standard library. The bootstrap resamples whole opening pairs. The two-sided test flips each pair's margin under equal strength. Both matches used local builds, and clocked results can vary with hardware and compiler.

## Engine and weights

The [search](src/wild-hunter-2/search.hpp) changes move ordering, pruning, extensions and responses to promotion threats. The [UCI interface](src/wild-hunter-2/main.cpp) reuses the main search worker and supports incremental updates to a game's move history. The [evaluator](src/wild-hunter-2/net.hpp) uses a revised neural projection and frame updates.

The evaluator continued from Cinder using fresh positions from Cinder searches. Offline training used static Stockfish 19 evaluations with both sides to move. The optimizer saw 67,108,864 examples covering 34,756,793 distinct positions. The release uses the moving average after 4,096 updates. The move guide bytes are unchanged from Cinder. Game records and match analysis supplied no training examples.

| Component | Learned coefficients |
|---|---:|
| Evaluator, including all expert rows | 6,943,809 |
| Transformer and forecast outputs | 181,378 |
| Conditional quiet ordering | 20,480 |
| Compiled quiet-move policy | 1,152 |
| Other compiled ordering terms | 26 |
| **Total** | **7,146,845** |

The model is 28,582,784 bytes. Its SHA-256 is `3c1252f95a279a68ef88c65f9d10084cb381cb6a0d620743f30f5af29d61f3d8`.

## Build and verify

Use GNU Make and a C++20 GCC toolchain on Linux. For the Windows cross-build use MinGW-w64 with POSIX threads.

```sh
make wild-hunter-2
make check-wild-hunter-2
make wild-hunter-2-linux
make wild-hunter-2-windows
python3 wild_hunter_2_scores.py
```

Check the weights and compiled policy with `python3 verify_wild_hunter_2.py`. To test the engine as well, run `python3 verify_wild_hunter_2.py bin/wild-hunter-2-linux-x64` on Linux or `py -3 verify_wild_hunter_2.py bin/wild-hunter-2.exe` on Windows. The check covers model discovery, UCI options, 197,281 move sequences at depth four and a 24,000-node search.

The Linux archive also includes `bin/wild-hunter-2-match` for reproducing the tested player on Zen 3 with a compatible Linux runtime. This launcher selects the release weights for the original match executable. It reports its original name `Checkmate Wing Keen`. Apply the four match settings listed above when using it. The SHA-256 of that executable is `752e00f6110b8a81f3d96e28be69c982f95e4e68494c46230f97e540f75a5135`.

[Archive checksums](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v6.0.0/SHA256SUMS)

## Data credits

- [Stockfish contributors](https://huggingface.co/datasets/official-stockfish/master-binpacks), public training binpacks under the [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/).
- [Stockfish developers](https://github.com/official-stockfish/Stockfish), offline evaluation, calibration and reference search.
- [Luminex T91](https://huggingface.co/datasets/changcheng967/luminex-t91-training-data), Chang Cheng, position labels and packaging under CC0.
- [Leela Chess Zero contributors](https://lczero.org/), underlying games under the [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/).
- [Lichess evaluations](https://huggingface.co/datasets/Lichess/chess-position-evaluations), public evaluation data under CC0.
- [Vondele's relabeled master binpacks](https://huggingface.co/datasets/vondele/master-binpacks_relabel/tree/5dda733e4253e3081e523f05b8d0509e71283945), additional BT4 evaluation labels.
