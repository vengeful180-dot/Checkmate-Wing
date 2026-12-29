# Checkmate Wing

**Wild Hunter 2.0** is an offline UCI chess engine for Windows and Linux. It uses a new search and a further-trained version of Cinder's neural evaluator, with **7,146,845 learned coefficients** in total. The player was tested as Blaze. This is the sixth Checkmate Wing release, tagged [v6.0.0](https://github.com/vengeful180-dot/Checkmate-Wing/releases/tag/v6.0.0).

## Download Wild Hunter 2.0

| Platform | Download | Select in a chess GUI |
|---|---|---|
| Windows x64 | [Windows ZIP](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v6.0.0/Wild-Hunter-2.0-Windows-x64.zip) | `bin/wild-hunter-2.exe` |
| Linux x64 | [Linux archive](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v6.0.0/Wild-Hunter-2.0-Linux-x64.tar.gz) | `bin/wild-hunter-2-linux-x64` |

Extract the **whole archive** and keep `bin` and `models` together. Both builds require an x86-64-v3 CPU with AVX2, BMI2 and FMA. Both packages contain the weights, C++20 inference source and verification scripts. You can play without Python, a GPU or a network connection.

[Setup and model guide](WILD-HUNTER-2.md) · [Weights only](https://raw.githubusercontent.com/vengeful180-dot/Checkmate-Wing/v6.0.0/models/runs/wild-hunter-2/play.cmn) · [Checksums](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v6.0.0/SHA256SUMS)

## Single-thread results

Wild Hunter 2.0 scored **522–502 against Cinder** and **506½–517½ against Koivisto**. Both matches used 800 ms plus 10 ms per move, one search thread and 64 MiB per side. Each opening was played twice with colors reversed.

| Opponent | Wins | Draws | Losses | Score | Relative Elo | 95% paired interval |
|---|---:|---:|---:|---:|---:|---:|
| Cinder v5.0.0 | 157 | 730 | 137 | 50.98% | +6.8 | −4.4 to +18.0 |
| Koivisto 9.0 | 212 | 589 | 223 | 49.46% | −3.7 | −17.7 to +10.2 |

Both intervals include zero. The matches were extended after the first results, so treat the intervals as descriptive. These tests leave the three players close in strength at this clock. Wild Hunter 2.0 has no official rating from these games.

[Match details and limits](WILD-HUNTER-2.md#strength) · [Recalculate the results](wild_hunter_2_scores.py)

## Build from source

Use a C++20 GCC toolchain and GNU Make. The checks use Python 3.

```sh
make wild-hunter-2
make check-wild-hunter-2
```

Run `./bin/wild-hunter-2` and enter `uci`, `model` and `quit` on separate lines. The engine reports `Checkmate Wing Wild Hunter 2.0`.

## Earlier players

Each release retains its own model, build targets and downloads.

| Player | Coefficients | Build and test | Downloads |
|---|---:|---|---|
| [Cinder v5.0.0](CINDER.md) | 7,146,845 | `make cinder check-cinder` | [Windows](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v5.0.0/Cinder-Windows-x64.zip) · [Linux](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v5.0.0/Cinder-Linux-x64.tar.gz) |
| [Veil v4.0.0](VEIL.md) | 7,146,845 | `make veil check-veil` | [Windows](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v4.0.0/Veil-Windows-x64.zip) · [Linux](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v4.0.0/Veil-Linux-x64.tar.gz) |
| [Wild Hunter v3.0.0](WILD-HUNTER.md) | 7,146,845 | `make wild-hunter check-wild-hunter` | [Windows](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v3.0.0/Wild-Hunter-Windows-x64.zip) · [Linux](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v3.0.0/Wild-Hunter-Linux-x64.tar.gz) |
| [Hunter v2.0.0](HUNTER.md) | 6,944,987 | `make hunter check-hunter` | [Windows](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v2.0.0/Hunter-Windows-x64.zip) · [Linux](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v2.0.0/Hunter-Linux-x64.tar.gz) |
| [Wing v1.0.0](MODEL.md) | 4,815,211 | `make check` | [Windows](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v1.0.0/Wing-Windows-x64.zip) · [Linux](https://github.com/vengeful180-dot/Checkmate-Wing/releases/download/v1.0.0/Wing-Linux-x64.tar.gz) |

Wing v1.0.0 is the four-expert player for the original 5M parameter limit. Hunter and Wild Hunter belong to the separate 7M and 8M experiments.
