# Checkmate Wing

A standalone CPU chess engine with **4,815,211 learned parameters**. Wing uses four material-phase experts, features for the safety of both kings, and a native C++20 search. It speaks UCI and plays offline.

## Download and play

| Platform | Download with weights | Select in a chess GUI |
|---|---|---|
| Windows x64 | [Wing for Windows](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v1.0.0/Wing-Windows-x64.zip) | `bin/wing.exe` |
| Linux x64 | [Wing for Linux](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v1.0.0/Wing-Linux-x64.tar.gz) | `bin/wing-linux-x64` |

Extract the **whole archive**, keep the `bin` and `models` folders together, then add the executable as a UCI engine. No GPU, Python, opening book, endgame files or other chess engine is required. Both downloads target x86-64-v3 CPUs with AVX2 and BMI2. For older x86-64 processors, build from source on the target computer.

[Weights only](https://github.com/vengeful180-dot/Checkmate-Wing/raw/refs/tags/v1.0.0/models/runs/peakFlank/step32768.cmn) · [Model details](MODEL.md) · [Checksums](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v1.0.0/SHA256SUMS)

The file uses Wing's own `.cmn` format. Load it with Wing. It is incompatible with Lc0 and Stockfish.

## Engine matches

The defaults are one thread and 32 MiB hash. Use the GUI to set **Threads**, **Hash** in MiB, and **Move Overhead** in milliseconds. The UCI name is `Checkmate Peak Wing`. The option called `Relay` controls an internal move-ordering heuristic. It has no connection to any other engine or network.

For an example with seven threads, send the following commands to the engine. Wait for `uciok` after `uci` and `readyok` after `isready`. The last line starts a search with ten minutes per side and a three-second increment.

```text
uci
setoption name Threads value 7
setoption name Hash value 3072
setoption name Move Overhead value 120
ucinewgame
isready
position startpos
go wtime 600000 btime 600000 winc 3000 binc 3000
```

A UCI referee should update both clocks each turn. The model stays frozen during play. Wing does not ponder.

## Build and verify

On Linux with a recent GCC and Make, run these commands from the repository root. The weights are already in the repository.

```sh
make
./bin/wing
```

Type `uci`, `model`, and `quit` on separate lines. The optional `make check` uses standard Python 3 to verify the weights, UCI response, parameter count and starting position move count through four plies. For Windows cross-compilation, `make windows` uses MinGW-w64 with POSIX threads.

To select another compatible checkpoint at startup, use `--model PATH`. The default path is `models/runs/peakFlank/step32768.cmn`.
