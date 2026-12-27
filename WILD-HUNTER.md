# Wing Wild Hunter v3.0.0

Wild Hunter adds a three-block transformer and a conditional move-ordering layer to Hunter. The engine is self-contained and uses 7,146,845 learned coefficients, including the frozen evaluator, every expert and the ordering weights compiled into the executable.

[Windows x64 ZIP](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v3.0.0/Wild-Hunter-Windows-x64.zip) · [Linux x64 archive](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v3.0.0/Wild-Hunter-Linux-x64.tar.gz) · [SHA-256 checksums](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v3.0.0/SHA256SUMS)

## Play

Extract the entire archive and keep [the model](models/runs/wild-hunter/play.cmn) in its supplied location. Add the executable to a UCI-compatible chess GUI.

| System | UCI program |
|---|---|
| Windows x64 | `bin/wild-hunter.exe` |
| Linux x64 | `bin/wild-hunter-linux-x64` |

Both portable builds target x86-64-v3 with AVX2, BMI2 and FMA. They locate the model relative to the executable, including when a GUI starts them from another directory. To specify a different path to the Wild Hunter file, pass `--model PATH` at startup.

The portable UCI name is `Checkmate Wing Wild Hunter`. The Linux archive also includes the original Zen 3 match executable behind `bin/wild-hunter-match`. It needs a compatible Linux runtime and reports its original experimental name, `Checkmate Wing Wild Trial`. The SHA-256 of that executable is `003984d0c51e492baceac1a6aaec32871532be76738f152d0a6730bdd02206cd`.

## How the transformer guides play

The position evaluator retains Hunter's four material phases and additional features for positions with queens. After completing depth five, the [search](src/wild-hunter/search.hpp) may send up to 16 candidate moves to the [transformer](src/wild-hunter/prism.hpp). It can skip this step if time is tight or the position has only one choice. Each candidate carries its search history and 32 projected [internal evaluator features](src/wild-hunter/latent.hpp).

The transformer has 64 hidden channels and four attention heads per block. It ranks candidates and estimates when another search iteration might correct a mistake or give up a good move. The engine uses these predictions to order rivals and adjust its soft time budget.

For up to two candidate lines the [quiet-move layer](src/wild-hunter/depth13.hpp) projects the final candidate representation into two 16-value vectors, one per side. Multiplying each by a shared 16 × 1,152 matrix produces bounded adjustments to Hunter's move-ordering scores. In eligible positions along the matching branch, the engine can reuse these adjustments for the next five half-moves without a transformer pass at every node. The extra top-move bonus from the earlier forecast experiment is disabled. The search still computes the position scores.

## Trained weights

| Component | Coefficients |
|---|---:|
| Hunter evaluator, including all expert rows | 6,943,809 |
| Compiled ordering terms | 26 |
| Compiled [quiet move policy](src/wild-hunter/crown15_weights.hpp) | 1,152 |
| Transformer and forecast outputs | 181,378 |
| Conditional quiet ordering | 20,480 |
| **Total** | **7,146,845** |

The 28,582,784-byte model file contains the entire Hunter network followed by the transformer and quiet-ordering sections. All three are needed for this player. Keep the earlier Hunter and original Wing models with their respective engines. The Wild Hunter model SHA-256 is

```text
55cb85839e620e2c38015a4091a821e2c7d69d4ca36a86e3a5e52c48e212434d
```

The transformer learned from 1,562,593 filtered training positions with two candidate continuations. During calibration on 76,529 additional supervised positions, the trainer also replayed examples from the earlier task to preserve quiet-move ordering. Hunter's original network stayed frozen. All learned weights are fixed during play. The engine needs no training archive, connection to an analysis service or GPU.

## Setup and builds

The reference configuration uses one thread, 32 MiB hash, `KPK` false, no pondering, no book and no tablebases. Send `ucinewgame` for every game and include both remaining clocks and increments on every turn. Reference Move Overhead was 10 ms for 0.8 s + 10 ms and 2.5 s + 40 ms, and 20 ms for 10 s + 100 ms. The `Relay` option controls an internal search heuristic. Time-limited and multithreaded results can vary across machines and builds.

Build on Linux with a recent C++20 GCC and GNU Make. The Windows cross-build uses MinGW-w64 with POSIX threads. Verification uses standard Python 3.

```sh
make wild-hunter
make check-wild-hunter
make wild-hunter-linux
make wild-hunter-windows
```

Run `python3 verify_wild_hunter.py` from the extracted archive or repository root to verify the model and compiled policy source. Supply an executable path to also check UCI startup, weight loading the 197,281 legal move sequences at depth four and a 24,000-node search from the initial position.

```sh
python3 verify_wild_hunter.py bin/wild-hunter-linux-x64
```

On Windows use `py -3 verify_wild_hunter.py bin/wild-hunter.exe`.

## Data credits

- [Stockfish contributors](https://huggingface.co/datasets/official-stockfish/master-binpacks), public training binpacks under the [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/).
- [Stockfish developers](https://github.com/official-stockfish/Stockfish), offline evaluation, calibration and reference search.
- [Luminex T91](https://huggingface.co/datasets/changcheng967/luminex-t91-training-data), Chang Cheng, position labels and packaging under CC0.
- [Leela Chess Zero contributors](https://lczero.org/), underlying games under the [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/).
- [Lichess evaluations](https://huggingface.co/datasets/Lichess/chess-position-evaluations), public evaluation data under CC0.
