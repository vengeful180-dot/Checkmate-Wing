# Wing Hunter v2.0.0

Hunter is a CPU chess engine with a fixed set of weights. The UCI name is `Checkmate Wing Hunter`. This is the experimental 7M track. [The original Wing](MODEL.md) remains available for the 5M track.

## What to download

[Windows x64 ZIP](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v2.0.0/Hunter-Windows-x64.zip) · [Linux x64 archive](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v2.0.0/Hunter-Linux-x64.tar.gz) · [SHA-256 checksums](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v2.0.0/SHA256SUMS)

Extract the complete archive. Select `bin/hunter.exe` on Windows or `bin/hunter-linux-x64` on Linux as a UCI engine. Both include [the frozen neural network](models/runs/hunter/play.cmn) and compiled ordering weights. The portable builds target x86-64-v3 CPUs with AVX2, BMI2 and FMA. They work offline, without Python or a GPU. Hunter and the original Wing use different checkpoint formats.

## Evaluation and search

[Routing](src/hunter/route.hpp) divides positions into four material phases. When queens remain in phase two, Hunter uses additional piece-square tables. It computes a position estimate from each player's perspective. Each includes 352 piece-square channels, 128 board relationship channels and 128 interactions. The relationship features describe threats, cover, overloaded defenders and how a king can escape.

[Search](src/hunter/search.hpp) uses a small move policy to rank quiet alternatives. It delays ranking siblings when an ordinary cached move may already settle the branch. It adjusts reductions using the move prior, tests whether forcing replies still work, and discounts move statistics as the position changes. Evaluation corrections and search history are transient. Send `ucinewgame` to reset game-specific state.

## Frozen weights

| Component | Coefficients |
|---|---:|
| Piece-square and state tables across experts | 6,309,600 |
| Board relationships | 477,824 |
| Context projections | 155,904 |
| Perspective merge and score | 481 |
| Original learned move ordering | 26 |
| Quiet move policy | 1,152 |
| **Total** | **6,944,987** |

All stored expert rows count. The network has 6,943,809 coefficients. The other 1,178 are part of the inference code. The loader checks the format, shape, length and CRC. Run `python3 verify_hunter.py` from the package or repository root to verify the checkpoint and policy with SHA-256. The network file is 27,775,280 bytes. Its digest is

```text
9d3b75d2fcf4eba94cee7ca77a3d349123ff052c02869f75a157cd80ffa8472c
```

## Training

The starting network came from a six-billion-position training pass and a focused value update. Hunter uses the moving average after a further 768 updates of 8,192 board slots. Training used a replay sample, independently searched targets, preservation of earlier estimates and a comparison loss at the positions that actually supplied the search scores. Those positions can occur at different depths and alternate which player is to move. The comparison accounts for this sign change and the search's existing corrections. Training inputs can recur. No external analysis is needed during play.

## Setup and builds

The reference matches used one search thread per engine, 32 MiB hash, `KPK` false, no pondering, no book and no tablebases. Set Move Overhead to 10 ms for the 800+10 and 2500+40 millisecond clocks or 20 ms for 10000+100. A GUI or referee should send both clocks and increments on every turn. The `Relay` option controls an internal search heuristic.

The Linux download also includes the original Zen 3 match executable behind `bin/hunter-match`. It needs a compatible Linux runtime. Its binary SHA-256 is `15fa8b0fa9bf3725c36e79dbb237eb1be94132b9782b79097f7f7cd202abd008`. The two portable builds locate Hunter's default checkpoint relative to their own executable. Time-limited or parallel searches can vary by build, operating system and hardware.

Build on Linux with a recent GCC supporting C++20 and GNU Make. The optional verification uses standard Python 3.

```sh
make hunter
make check-hunter
make hunter-linux
make hunter-windows
```

The Windows cross-build uses MinGW-w64 with POSIX threads. The source targets output files in `bin`. To load an alternate compatible Hunter-format model, pass `--model PATH` at startup.

## Data credits

- [Stockfish contributors](https://huggingface.co/datasets/official-stockfish/master-binpacks), public training binpacks under the [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/).
- [Stockfish developers](https://github.com/official-stockfish/Stockfish), offline evaluation, calibration and reference search.
- [Luminex T91](https://huggingface.co/datasets/changcheng967/luminex-t91-training-data), Chang Cheng, position labels and packaging under CC0.
- [Leela Chess Zero contributors](https://lczero.org/), underlying games under the [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/).
- [Lichess evaluations](https://huggingface.co/datasets/Lichess/chess-position-evaluations), public evaluation data under CC0.
