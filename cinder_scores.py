"""Recompute the Wing Cinder v5.0.0 results from aggregate counts, using only Python."""
import math

# Wins, draws and losses are from Cinder's perspective. Each histogram counts
# openings on which Cinder earned 0, 0.5, 1, 1.5 or 2 points across both colors.
MATCHES = (
    ("Veil v4.0.0", (125, 302, 85), (7, 52, 106, 76, 15), None),
    ("Seer 2.6.0", (111, 109, 36), (3, 11, 42, 52, 20), 3576),
    ("Koivisto 9.0", (55, 134, 67), (7, 34, 56, 26, 5), 3633),
    ("Stockfish 19", (7, 48, 73), (22, 24, 16, 2, 0), None),
)


def relative(fraction):
    return 400 * math.log10(fraction / (1 - fraction))


def local_rating(fraction, anchors):
    """Match the observed score to the mean expectation against equal-sized panels."""
    low, high = 0.0, 7000.0
    for _ in range(64):
        rating = (low + high) / 2
        expected = sum(1 / (1 + 10 ** ((a - rating) / 400)) for a in anchors)
        if expected < fraction * len(anchors):
            low = rating
        else:
            high = rating
    return (low + high) / 2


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


def combined():
    anchors, sizes, points = [], [], 0
    weights = [1]
    for _, wdl, bins, anchor in MATCHES:
        if anchor is not None:
            anchors.append(anchor)
            sizes.append(sum(wdl))
            points += wdl[0] + wdl[1] / 2
            weights = convolve(weights, distribution(wdl, bins))
    if len(anchors) != 2 or sizes[0] != sizes[1]:
        raise ValueError("Expected two equally sized rating panels")
    low, high = bounds(weights)
    return tuple(local_rating(p, anchors) for p in (points / sum(sizes), low, high))


def main():
    for name, wdl, bins, anchor in MATCHES:
        score, elo, low, high = calculate(wdl, bins)
        print(f"Cinder vs {name} over {sum(wdl)} games at 800 ms + 10 ms")
        print(f"  {score:.2%} of points, relative Elo {elo:+.2f} (95% interval {low:+.2f} to {high:+.2f})")
        if anchor is not None:
            print(f"  Local estimate with {name} fixed at {anchor:,} Elo is {elo + anchor:,.2f}")
    print(f"Veil comparison, paired randomization p = {paired_test(MATCHES[0][2]):.6f}")
    estimate, low, high = combined()
    print(f"Two-reference local estimate {estimate:,.2f} Elo (95% interval {low:,.2f} to {high:,.2f})")


if __name__ == "__main__":
    main()
