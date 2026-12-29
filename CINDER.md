# Wing Cinder v5.0.0

Cinder is an offline UCI chess engine with **7,146,845 learned coefficients**. It uses a single evaluation network, a transformer for move ordering and a search that adjusts how deeply it rechecks promising moves.

[Windows x64 ZIP](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v5.0.0/Cinder-Windows-x64.zip) · [Linux x64 archive](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v5.0.0/Cinder-Linux-x64.tar.gz) · [SHA-256 checksums](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v5.0.0/SHA256SUMS)

## Play

Extract the entire archive and keep the `bin` and `models` directories together. Add the executable to a UCI chess GUI.

| System | UCI program |
|---|---|
| Windows x64 | `bin/cinder.exe` |
| Linux x64 | `bin/cinder-linux-x64` |

Both builds target x86-64-v3 CPUs with AVX2, BMI2 and FMA. They report `Checkmate Wing Cinder` and find [the model](models/runs/cinder/play.cmn) relative to the executable. To supply its location explicitly, pass `--model PATH`. The engine runs on the CPU without a network connection, GPU, opening book or external engine.

## Strength

Cinder won an initial 128-game screen against Veil by 70–58. The table below reports only fresh games played after that screen. Every match used **800 ms + 10 ms per move**, one search thread and 64 MiB hash per side. In each match, both engines played both colors from every opening. Twenty games could run at once on the two logical threads of ten physical cores of a Ryzen 9 5900X. The two sides of each game shared its logical CPU.

| Opponent | W–D–L for Cinder | Points | Relative Elo | 95% interval |
|---|---:|---:|---:|---:|
| Veil v4.0.0 | 125–302–85 | 276/512 | +27.2 | +8.1 to +46.4 |
| Seer 2.6.0 | 111–109–36 | 165½/256 | +104.9 | +74.4 to +135.4 |
| Koivisto 9.0 | 55–134–67 | 122/256 | −16.3 | −43.7 to +10.9 |
| Stockfish 19 | 7–48–73 | 31/128 | −198.2 | −250.3 to −153.0 |

Cinder scored 140/256 with White and 136/256 with Black against Veil, winning 91 opening pairs, drawing 106 and losing 59. It scored 67½, 67, 66½ and 75 in the four blocks of 128 games. The two-sided paired randomization test gives p = 0.0077. As a sensitivity check, correcting across four separate 512-game candidate comparisons against Veil gives p = 0.0308. The comparison used the same executable for both players. Only the evaluator weights changed.

All games finished without forfeits or retries. Every decisive game ended by checkmate. The opening checks excluded training layouts and their reflections. Three later endgame positions in the Veil match matched layouts in the training pool after at least 70 played half-moves. Omitting their three opening pairs leaves 272/506 (53.75%, +26.1 Elo). The table includes every game.

### Local rating estimate

The 25 December 2026 [CCRL Blitz](https://computerchess.org.uk/404/rating_list_all.html) snapshot used by the project listed Seer 2.6.0 at 3,576 and Koivisto 9.0 at 3,633. The 512 games against those two single-CPU references yielded 166 wins, 243 draws and 103 losses. Cinder's **3,647.8 Elo** estimate is the rating that predicts this combined score under the 400-point logistic formula. The 95% interval, **3,627.8–3,668.0**, holds the two reference ratings fixed.

The two opponents individually project Cinder to 3,680.9 and 3,616.7. This spread illustrates the uncertainty from using ratings measured at a different clock. The interval covers game sampling alone. This is a local estimate, with no official rating assigned to Cinder.

The Stockfish result is separate. Stockfish played at skill 20 with strength limiting off, one principal variation and no pondering or tablebases. Cinder scored seven checkmates and lost the match. Cinder, Veil, Koivisto and Stockfish used 10 ms move overhead. Seer exposes no overhead option. Both Wing players had KPK disabled.

Run `python3 cinder_scores.py` to reproduce the scores, paired confidence intervals and local performance estimate from the five possible point totals per opening. The script resamples complete pairs within each opponent and combines the two independent distributions for the rating estimate. The direct Veil and Stockfish tests stay separate.

## What changed since Veil

Cinder keeps the [search](src/veil/search.hpp), [evaluation code](src/veil/net.hpp), move guide and time manager from Veil. Cinder's [UCI entry point](src/cinder/main.cpp) loads the new weights by default.

1. Veil searched 65,536 fresh training histories. Sampling positions it actually evaluated and removing protected or duplicate layouts left 34,687,387 training boards.
2. An offline scorer used the Stockfish 19 network to evaluate each eligible board with either side on move. The target moved each Veil score 72% toward the corresponding static teacher score, with a cap on the size of the correction.
3. Two shuffled passes drew 33,554,432 positions apiece, covering 34,650,601 distinct boards in total. The deployed model uses the final exponential moving average after 4,096 optimizer updates. The original guide bytes are unchanged.

The release contains Wing's inference source and model. All learning and teacher evaluation took place before the games. Cinder runs without Stockfish and does not consult the training positions during play.

| Component | Coefficients |
|---|---:|
| Evaluator, including all expert rows | 6,943,809 |
| Transformer and forecast outputs | 181,378 |
| Conditional quiet ordering | 20,480 |
| Compiled quiet-move policy | 1,152 |
| Other compiled ordering terms | 26 |
| **Total** | **7,146,845** |

The 28,582,784-byte model has SHA-256 `19fad6b1679b693d4500c91386fc3ce957ee0c3d330eb0c5ab1bbfd8fee062a0`.

## Build and verify

Use a C++20 GCC toolchain and GNU Make on Linux. The Windows cross-build uses MinGW-w64 with POSIX threads.

```sh
make cinder
make check-cinder
make cinder-linux
make cinder-windows
```

Verify the weight sections and compiled policy source with `python3 verify_cinder.py`. To test UCI startup, model discovery, the initial position's 197,281 legal move sequences at depth four and a 24,000-node search, supply the engine path.

```sh
python3 verify_cinder.py bin/cinder-linux-x64
```

On Windows use `py -3 verify_cinder.py bin/cinder.exe`.

The Linux package also provides `bin/cinder-match`. It launches the exact Zen 3 executable used in the matches with the Cinder weights. This build requires a compatible Linux runtime and reports its original search name, `Checkmate Wing Keen`. Its SHA-256 is `ebdff33446719a5e477629113cda59ab618ea602b0101b9ece332a9438b37037`. The portable builds have their own executable hashes. Performance under time controls can vary across hardware, compilers and operating systems.

## Data credits

- [Stockfish contributors](https://huggingface.co/datasets/official-stockfish/master-binpacks), public training binpacks under the [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/).
- [Stockfish developers](https://github.com/official-stockfish/Stockfish), offline evaluation, calibration and reference search.
- [Luminex T91](https://huggingface.co/datasets/changcheng967/luminex-t91-training-data), Chang Cheng, position labels and packaging under CC0.
- [Leela Chess Zero contributors](https://lczero.org/), underlying games under the [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/).
- [Lichess evaluations](https://huggingface.co/datasets/Lichess/chess-position-evaluations), public evaluation data under CC0.
- [Vondele's relabeled master binpacks](https://huggingface.co/datasets/vondele/master-binpacks_relabel/tree/5dda733e4253e3081e523f05b8d0509e71283945), additional BT4 evaluation labels.
