"""Recount Wild Hunter 2.0 at 800 ms + 10 ms from public aggregates.

Each line gives the wins, draws and losses from Wild Hunter 2.0's perspective
and the number of openings that scored 0, 0.5, 1, 1.5 or 2 points across
the two games. Extensions followed the first result in each match.
"""
import math

STAGES = {
    "Cinder v5.0.0": (
        ((75, 362, 75), (5, 53, 139, 55, 4)),
        ((82, 368, 62), (5, 40, 147, 58, 6)),
    ),
    "Koivisto 9.0": (
        ((22, 69, 37), (1, 28, 21, 13, 1)),
        ((190, 520, 186), (25, 96, 198, 108, 21)),
    ),
}


def together(stages):
    first, second = stages
    return tuple(tuple(i + j for i, j in zip(x, y)) for x, y in zip(first, second))


def relative(fraction):
    return 400 * math.log10(fraction / (1 - fraction))


def convolve(a, b):
    product = [0] * (len(a) + len(b) - 1)
    for i, count in enumerate(b):
        if count:
            for j, value in enumerate(a):
                product[i + j] += count * value
    return product


def distribution(wdl, bins):
    """Represent the whole-pair bootstrap by exact integer multiplicities."""
    wins, draws, losses = wdl
    n = sum(bins)
    if n * 2 != wins + draws + losses or sum(i * k for i, k in enumerate(bins)) != 2 * wins + draws:
        raise ValueError("Inconsistent match counts")
    weights = [1]
    for _ in range(n):
        weights = convolve(weights, bins)
    if sum(weights) != n ** n:
        raise ArithmeticError("Incorrect probability mass")
    return weights


def bounds(weights):
    mass = sum(weights)

    def cutoff(k):
        running = 0
        for i, count in enumerate(weights):
            running += count
            if 40 * running >= k * mass:
                return i / (len(weights) - 1)
        raise ArithmeticError("Missing quantile")

    return cutoff(1), cutoff(39)


def calculate(wdl, bins):
    fraction = (wdl[0] + wdl[1] / 2) / sum(wdl)
    lower, upper = bounds(distribution(wdl, bins))
    return fraction, relative(fraction), relative(lower), relative(upper)


def paired_test(bins):
    """Two-sided randomization test that swaps both colors in a pair together."""
    a, b = bins[1] + bins[3], bins[0] + bins[4]
    delta = abs(bins[3] - bins[1] + 2 * (bins[4] - bins[0]))
    extreme = sum(math.comb(a, i) * math.comb(b, j)
                  for i in range(a + 1) for j in range(b + 1)
                  if abs(2 * i - a + 2 * (2 * j - b)) >= delta)
    return extreme / 2 ** (a + b)


def report(name, wdl, bins):
    score, gap, low, high = calculate(wdl, bins)
    points = wdl[0] + wdl[1] / 2
    print(f"{name:<31} {points:g}/{sum(wdl)}  {score:.2%}  {gap:+.2f} Elo  "
          f"95% interval [{low:+.2f}, {high:+.2f}]  p = {paired_test(bins):.4f}")


def main():
    print("Wild Hunter 2.0 at 800 ms + 10 ms. Intervals use complete opening pairs.")
    for name, stages in STAGES.items():
        report(name + " first stage", *stages[0])
        report(name + " extension", *stages[1])
        report(name + " total", *together(stages))
    # Koivisto timed out twice. The return game was drawn in each pair.
    wdl, bins = together(STAGES["Koivisto 9.0"])
    w, d, losses = wdl
    clean = list(bins)
    clean[3] -= 2
    report("Koivisto without timeout pairs", (w - 2, d - 2, losses), clean)
    print("The totals include both stages. The intervals are descriptive after extension.")


if __name__ == "__main__":
    main()
