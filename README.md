# Checkmate Wing

**Wing Wild Hunter** is the latest offline UCI chess engine in this repository. It adds a small transformer to Hunter and uses its predictions to order moves up to five half-moves into a line. All 7,146,845 learned coefficients are included. Play runs on the CPU.

| Platform | Download v3.0.0 | Select in a chess GUI |
|---|---|---|
| Windows x64 | [Wild Hunter for Windows](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v3.0.0/Wild-Hunter-Windows-x64.zip) | `bin/wild-hunter.exe` |
| Linux x64 | [Wild Hunter for Linux](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v3.0.0/Wild-Hunter-Linux-x64.tar.gz) | `bin/wild-hunter-linux-x64` |

Extract the **whole archive**. Keep the `bin` and `models` directories together and select the executable in a UCI chess GUI. Both packages include the same frozen weights, C++20 inference source and verification script. The portable builds require an x86-64-v3 CPU with AVX2, BMI2 and FMA. Playing requires no GPU, Python or external engine.

[Model and setup guide](WILD-HUNTER.md) · [Weights only](https://raw.githubusercontent.com/vengeful180-dot/Checkmate-Wing/v3.0.0/models/runs/wild-hunter/play.cmn) · [Checksums](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v3.0.0/SHA256SUMS)

## Build Wild Hunter

From the repository root with GCC and GNU Make, run

```sh
make wild-hunter
./bin/wild-hunter
```

Type `uci`, `model` and `quit` on separate lines. The portable UCI name is `Checkmate Wing Wild Hunter`. To verify the model and run a move-generation test, use `make check-wild-hunter` with Python 3 installed.

## Earlier players

Use the supplied weights for each version. The original build targets remain available.

| Player | Coefficients | Build and test | Downloads |
|---|---:|---|---|
| [Hunter v2.0.0](HUNTER.md) | 6,944,987 | `make hunter check-hunter` | [Windows](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v2.0.0/Hunter-Windows-x64.zip) · [Linux](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v2.0.0/Hunter-Linux-x64.tar.gz) |
| [Wing v1.0.0](MODEL.md) | 4,815,211 | `make check` | [Windows](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v1.0.0/Wing-Windows-x64.zip) · [Linux](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v1.0.0/Wing-Linux-x64.tar.gz) |

Wing v1.0.0 is the four-expert player for the original 5M parameter limit. Hunter and Wild Hunter belong to the separate 7M and 8M experiments.
