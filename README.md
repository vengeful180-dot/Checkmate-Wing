# Checkmate Wing

**Wing Veil v4.0.0** is an offline UCI chess engine for Windows and Linux. It uses 7,146,845 learned coefficients. Veil updates the position evaluator, quiet-move ordering and search depth decisions in Wild Hunter.

**3,605 Elo** is Veil's local performance estimate at **2.5 seconds + 40 ms per move**, based on 1,024 games against Seer 2.6.0. The 95% interval is **3,593–3,618**, holding Seer's reference rating fixed at 3,576. This is a one-opponent estimate under local conditions. Veil has no official CCRL rating from this study.

| Platform | Download v4.0.0 | Select in a chess GUI |
|---|---|---|
| Windows x64 | [Veil for Windows](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v4.0.0/Veil-Windows-x64.zip) | `bin/veil.exe` |
| Linux x64 | [Veil for Linux](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v4.0.0/Veil-Linux-x64.tar.gz) | `bin/veil-linux-x64` |

Extract the **whole archive**. Keep the `bin` and `models` directories together and select the executable in a UCI chess GUI. Both packages include the model, C++20 inference source and verification scripts. The portable builds require an x86-64-v3 CPU with AVX2, BMI2 and FMA. Playing requires no GPU, Python or external engine.

[Model and setup guide](VEIL.md) · [Weights only](https://raw.githubusercontent.com/vengeful180-dot/Checkmate-Wing/v4.0.0/models/runs/veil/play.cmn) · [Checksums](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v4.0.0/SHA256SUMS)

## Match results

| Opponent | Veil wins | Draws | Veil losses | Veil score | Relative Elo |
|---|---:|---:|---:|---:|---:|
| Seer 2.6.0 | 226 | 658 | 140 | 555/1,024 (54.20%) | +29.2 |
| Wild Hunter v3.0.0 | 73 | 393 | 46 | 269½/512 (52.64%) | +18.3 |

Veil led Wild Hunter with both colors and in each of four sets of 128 games. The 95% interval for the difference was **+4.8 to +32.0 Elo**. Both matches used one thread and 32 MiB hash per side, with colors reversed from every opening. [Match conditions and limits](VEIL.md#strength) · [Recalculate the estimates](veil_scores.py)

## Build Veil

From the repository root with GCC and GNU Make, run

```sh
make veil
./bin/veil
```

Type `uci`, `model` and `quit` on separate lines. The portable UCI name is `Checkmate Wing Veil`. To verify the model, move generation and search, use `make check-veil` with Python 3 installed.

## Earlier players

Use the supplied weights for each version. The original build targets remain available.

| Player | Coefficients | Build and test | Downloads |
|---|---:|---|---|
| [Wild Hunter v3.0.0](WILD-HUNTER.md) | 7,146,845 | `make wild-hunter check-wild-hunter` | [Windows](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v3.0.0/Wild-Hunter-Windows-x64.zip) · [Linux](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v3.0.0/Wild-Hunter-Linux-x64.tar.gz) |
| [Hunter v2.0.0](HUNTER.md) | 6,944,987 | `make hunter check-hunter` | [Windows](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v2.0.0/Hunter-Windows-x64.zip) · [Linux](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v2.0.0/Hunter-Linux-x64.tar.gz) |
| [Wing v1.0.0](MODEL.md) | 4,815,211 | `make check` | [Windows](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v1.0.0/Wing-Windows-x64.zip) · [Linux](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v1.0.0/Wing-Linux-x64.tar.gz) |

Wing v1.0.0 is the four-expert player for the original 5M parameter limit. Hunter and Wild Hunter belong to the separate 7M and 8M experiments.
