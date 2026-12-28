"""Reproduce the two Veil v4 performance estimates from aggregate opening-pair counts."""
import math

# Each bin counts openings where Veil scored 0, 0.5, 1, 1.5 or 2 points across both colors.
# These frequencies are sufficient to recompute the pair bootstrap without the game logs.
MATCHES = (
    ("Seer 2.6.0", (226, 658, 140), (12, 82, 249, 146, 23), 3576),
    ("Wild Hunter v3.0.0", (73, 393, 46), (0, 34, 167, 49, 6), None),
)


def elo(p):
    return 400 * math.log10(p / (1 - p))


def calculate(wdl, bins):
    n = sum(bins)
    w, d, losses = wdl
    total = sum(i * count for i, count in enumerate(bins))
    if w + d + losses != 2 * n or 2 * w + d != total:
        raise ValueError("Inconsistent opening-pair counts")

    # Count exact bootstrap outcomes, keeping each pair intact.
    dist = [1]
    for _ in range(n):
        nxt = [0] * (len(dist) + 4)
        for k, count in enumerate(bins):
            if count:
                for j, weight in enumerate(dist):
                    nxt[k+j] += count * weight
        dist = nxt
    mass = n ** n
    if sum(dist) != mass:
        raise ArithmeticError("Incorrect probability mass")

    def boundary(q):
        acc = 0
        for j, weight in enumerate(dist):
            acc += weight
            if 40 * acc >= q * mass:
                return elo(j / (4 * n))
        raise ArithmeticError("No matching quantile")

    p = total / (4 * n)
    return p, elo(p), boundary(1), boundary(39)


def main():
    for name, wdl, bins, reference in MATCHES:
        p, gap, low, high = calculate(wdl, bins)
        print(f"Veil vs {name} over {sum(wdl):,} games at 2.5 s + 40 ms")
        print(f"  {p:.2%} of points, relative Elo {gap:+.2f} (95% interval {low:+.2f} to {high:+.2f})")
        if reference is not None:
            print(f"  Local estimate with {name} at {reference:,} Elo held fixed")
            print(f"  {reference + gap:,.2f} (95% interval {reference + low:,.2f} to {reference + high:,.2f})")


if __name__ == "__main__":
    main()
