# Checkmate Wing

**Hunter** is the latest offline UCI chess engine in this repository. It uses 6,944,987 learned coefficients across its value model and move ordering. Both builds run on the CPU and include the weights.

| Platform | Download Hunter v2.0.0 | Select in a chess GUI |
|---|---|---|
| Windows x64 | [Hunter for Windows](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v2.0.0/Hunter-Windows-x64.zip) | `bin/hunter.exe` |
| Linux x64 | [Hunter for Linux](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v2.0.0/Hunter-Linux-x64.tar.gz) | `bin/hunter-linux-x64` |

Extract the **whole archive** and keep `bin` and `models` together. Add the executable in your UCI chess GUI. Both builds target x86-64-v3 CPUs with AVX2, BMI2 and FMA. No GPU, Python, opening book or external engine is required to play.

[Hunter model and settings](HUNTER.md) · [Weights only](https://github.com/vengeful180-dot/Checkmate-Wing/raw/refs/tags/v2.0.0/models/runs/hunter/play.cmn) · [Checksums](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v2.0.0/SHA256SUMS)

## Build Hunter

From the repository root with GCC and GNU Make, run

```sh
make hunter
./bin/hunter
```

The UCI name is `Checkmate Wing Hunter`. To test the program, type `uci`, `model`, and `quit` on separate lines. The optional `make check-hunter` uses standard Python 3. See [the build instructions](HUNTER.md#setup-and-builds) for portable and Windows builds.

## Original Wing v1.0.0

The original four-expert player has 4,815,211 learned coefficients and stays within the 5M track. The original source, model and Make targets remain available. Run `make` and `make check` to build and verify it. Use each engine with its own supplied weights.

[Wing for Windows](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v1.0.0/Wing-Windows-x64.zip) · [Wing for Linux](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v1.0.0/Wing-Linux-x64.tar.gz) · [Wing model card](MODEL.md) · [Original documentation](https://github.com/vengeful180-dot/Checkmate-Wing/tree/v1.0.0)
