# Wing v1.0.0

| Component | Learned coefficients |
|---|---:|
| Frozen network, including inactive experts | 4,815,185 |
| Capture ordering | 9 |
| Quiet move ordering and scale | 17 |
| **Inference total** | **4,815,211** |

[The model](models/runs/peakFlank/step32768.cmn) is 19,260,784 bytes. Its SHA-256 is `b829ae13cc48f9403286b77d70176f1392155ed7baa389db0a0afe129e84ecef`. Run `python3 verify.py` to check the file. The engine converts most weights to 16-bit integers during loading. The `model` command reports the in-memory weight payload separately from the file size.

## Evaluation

[Routing](src/wing/route.hpp) counts the knights, bishops, rooks and queens of both colors with weights 1, 1, 2 and 4. Thresholds of 8, 16 and 22 select the material phase. The feature map also tracks whether the two kings occupy opposite wings. Less common advanced-king positions share rows with a lower phase. [Board features](src/wing/features.hpp) include pressure around each king and available checks.

The paired evaluator combines 352 frame channels, 128 contact channels and 128 interactions in a shared 608-to-16 projection. [The loader and evaluator](src/wing/net.hpp) validate the shape, checksum and parameter count. [Search](src/wing/search.hpp) uses incremental updates, a transposition table and learned move ordering. Game-specific search history resets on `ucinewgame`.

## Training and scope

This release contains the inference source and one frozen checkpoint. Wing continued from an earlier four-expert network. The final training stage took 32,768 updates of 8,192 records, including repeated positions. Sources included T91 positions, public Lichess analysis, paired side-to-move labels and legal alternative moves. Stockfish supplied offline training labels. No training corpus, precomputed position scores or teacher process is needed for play.

The original Linux match executable is included as `bin/checkmate-peak-wing` in the Linux archive. Its SHA-256 is `6584e68d8d2ad27c29472aec3c4ce4ae2e425c170fc1bf218c87de2b1b20b545`. It targets Zen 3 and depends on a recent Linux runtime. For general use, prefer the static Linux executable or the Windows executable listed in the README. Both release builds matched the original moves, scores and principal variations on 24 single-thread, 24,000-node searches. The Windows build was tested under Wine. Timed and multithreaded searches can vary.

## Data credits

- Chang Cheng, [Luminex T91 Chess Training Data](https://huggingface.co/datasets/changcheng967/luminex-t91-training-data), 2026. Relabeling and packaging under CC0.
- [Leela Chess Zero contributors](https://lczero.org/), underlying self-play games under the [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/).
- [Lichess contributors](https://huggingface.co/datasets/Lichess/chess-position-evaluations), public evaluation data under CC0.
- [Stockfish developers](https://github.com/official-stockfish/Stockfish), offline evaluation and testing.
