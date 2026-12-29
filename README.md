# Checkmate Wing

**Wing Cinder v5.0.0** is an offline UCI chess engine for Windows and Linux. Cinder beat Veil v4.0.0 **276–236** over 512 fresh games at **800 ms + 10 ms per move**. That gives Cinder a **+27.2 Elo** advantage at this clock, with a 95% opening-pair interval of +8.1 to +46.4 Elo.

Cinder uses Veil’s search and keeps the model size at 7,146,845 coefficients. The new evaluator learned from positions that Veil encountered in its own search. At play time Cinder needs only a CPU and the included model.

## Download Cinder

| Platform | Download v5.0.0 | Select in a chess GUI |
|---|---|---|
| Windows x64 | [Cinder for Windows](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v5.0.0/Cinder-Windows-x64.zip) | `bin/cinder.exe` |
| Linux x64 | [Cinder for Linux](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v5.0.0/Cinder-Linux-x64.tar.gz) | `bin/cinder-linux-x64` |

Extract the **whole archive** and keep the `bin` and `models` directories together. Both builds require an x86-64-v3 CPU with AVX2, BMI2 and FMA. Both packages include the weights, C++20 inference source and verification scripts. You can play without Python, a GPU or a network connection.

[Setup and model guide](CINDER.md) · [Weights only](https://raw.githubusercontent.com/vengeful180-dot/Checkmate-Wing/v5.0.0/models/runs/cinder/play.cmn) · [Checksums](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v5.0.0/SHA256SUMS)

## Strength

Cinder's **local performance estimate is 3,648 Elo** at 800 ms + 10 ms. It scored 287½/512 against Seer and Koivisto. Holding their archived reference ratings fixed gives a 95% sampling interval of 3,628–3,668. The opponents give different individual estimates, and Cinder has no official CCRL rating from this study.

| Opponent | Cinder wins | Draws | Cinder losses | Cinder points | Relative Elo |
|---|---:|---:|---:|---:|---:|
| Veil v4.0.0 | 125 | 302 | 85 | 276/512 (53.91%) | +27.2 |
| Seer 2.6.0 | 111 | 109 | 36 | 165½/256 (64.65%) | +104.9 |
| Koivisto 9.0 | 55 | 134 | 67 | 122/256 (47.66%) | −16.3 |
| Stockfish 19, unrestricted | 7 | 48 | 73 | 31/128 (24.22%) | −198.2 |

The four matches used separate openings, each played with both colors. Only Seer and Koivisto contribute to the 3,648 estimate. Veil's published estimate uses a different clock and opponent set. The direct match measures the difference between the two releases.

[Match conditions and limits](CINDER.md#strength) · [Recalculate the estimates](cinder_scores.py)

## Build Cinder

Use a C++20 GCC toolchain and GNU Make. The last command requires Python 3.

```sh
make cinder
make check-cinder
```

Run `./bin/cinder` and enter `uci`, `model` and `quit` on separate lines. The portable engine identifies itself as `Checkmate Wing Cinder`.

## Earlier players

Use the supplied weights for each version. The original build targets remain available.

| Player | Coefficients | Build and test | Downloads |
|---|---:|---|---|
| [Veil v4.0.0](VEIL.md) | 7,146,845 | `make veil check-veil` | [Windows](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v4.0.0/Veil-Windows-x64.zip) · [Linux](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v4.0.0/Veil-Linux-x64.tar.gz) |
| [Wild Hunter v3.0.0](WILD-HUNTER.md) | 7,146,845 | `make wild-hunter check-wild-hunter` | [Windows](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v3.0.0/Wild-Hunter-Windows-x64.zip) · [Linux](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v3.0.0/Wild-Hunter-Linux-x64.tar.gz) |
| [Hunter v2.0.0](HUNTER.md) | 6,944,987 | `make hunter check-hunter` | [Windows](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v2.0.0/Hunter-Windows-x64.zip) · [Linux](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v2.0.0/Hunter-Linux-x64.tar.gz) |
| [Wing v1.0.0](MODEL.md) | 4,815,211 | `make check` | [Windows](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v1.0.0/Wing-Windows-x64.zip) · [Linux](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v1.0.0/Wing-Linux-x64.tar.gz) |

Wing v1.0.0 is the four-expert player for the original 5M parameter limit. Hunter and Wild Hunter belong to the separate 7M and 8M experiments.
