"""Exact finite-table memory calculations for a nonempty list of binary tasks.

Run "python graphs.py" for exhaustive small-graph and boundary tests. Both
optimization searches can take exponential time. The returned clique is a
witness to a lower bound and is not required to be maximum.
"""

from itertools import combinations, product
from math import isfinite


def _indices(mask):
    while mask:
        b = mask & -mask
        yield b.bit_length() - 1
        mask ^= b


def _relations(prob, eps):
    """Compare binary64 inputs as exact dyadics to avoid rounded subtractions."""
    e = float(eps)
    p = [list(map(float, row)) for row in prob]
    if not p or not p[0] or any(len(row) != len(p[0]) for row in p):
        raise ValueError("expected a nonempty rectangular probability table")
    if any(not 0 <= x <= 1 for row in p for x in row):
        raise ValueError("probabilities must be in [0,1]")
    if not isfinite(e) or e < 0:
        raise ValueError("expected a finite nonnegative tolerance")
    # Every denominator is a power of two, so the largest is a common multiple.
    d = max(x.as_integer_ratio()[1] for row in p for x in row)
    a, b = e.as_integer_ratio()
    d = max(d, b)
    radius = a * (d // b)
    rows = [[u * (d // v) for u, v in map(float.as_integer_ratio, row)] for row in p]
    conflict = [0] * len(p)
    near = [1 << i for i in range(len(p))]
    for i, j in combinations(range(len(p)), 2):
        gap = max(abs(x - y) for x, y in zip(rows[i], rows[j]))
        if gap > 2 * radius:
            conflict[i] |= 1 << j
            conflict[j] |= 1 << i
        if gap <= radius:
            near[i] |= 1 << j
            near[j] |= 1 << i
    return conflict, near


def _clique(adj):
    """Try each seed and greedily retain the most common neighbors."""
    best = []
    for i, pool in enumerate(adj):
        chosen = [i]
        while pool and len(chosen) + pool.bit_count() > len(best):
            j = max(_indices(pool), key=lambda v: (adj[v] & pool).bit_count())
            chosen.append(j)
            pool &= adj[j]
        if len(chosen) > len(best):
            best = chosen
    return best


def _color(adj, clique):
    """Exact saturation-degree branch and bound with interchangeable colors."""
    n = len(adj)
    best = list(range(n))
    k = n
    colors = [-1] * n
    # Forbidden colors are bit sets, updated only for uncolored neighbors.
    forbidden = [0] * n
    left = (1 << n) - 1
    for c, i in enumerate(clique):
        left ^= 1 << i
        colors[i] = c
        for j in _indices(adj[i] & left):
            forbidden[j] |= 1 << c

    def search(todo, used):
        nonlocal k, best
        if used >= k or k == len(clique):
            return
        if not todo:
            k, best = used, colors.copy()
            return
        i = max(_indices(todo), key=lambda v: (forbidden[v].bit_count(),
                                                (adj[v] & todo).bit_count()))
        rest = todo ^ (1 << i)
        # Try every legal existing color and just one unused color. A permutation
        # fixes the precolored clique and makes all unused-color choices equivalent.
        for c in _indices(((1 << (used + 1)) - 1) & ~forbidden[i]):
            if k == len(clique) or max(used, c + 1) >= k:
                return
            colors[i] = c
            bit = 1 << c
            changed = [j for j in _indices(adj[i] & rest) if not forbidden[j] & bit]
            for j in changed:
                forbidden[j] |= bit
            search(rest, max(used, c + 1))
            for j in changed:
                forbidden[j] ^= bit
        colors[i] = -1

    search(left, len(clique))
    return k, best


def _cover(near, lower):
    """Minimum number of original rows covering all rows within the radius."""
    n = len(near)
    all_rows = (1 << n) - 1
    # One maximum-by-inclusion ball can replace each dominated or duplicate ball.
    centers = []
    for i in sorted(range(n), key=lambda j: -near[j].bit_count()):
        if all(near[i] & ~near[j] for j in centers):
            centers.append(i)
    keep = sum(1 << i for i in centers)
    options = [s & keep for s in near]  # symmetric relation
    order = sorted(range(n), key=lambda i: options[i].bit_count())
    best, pending = [], all_rows
    while pending:
        c = max(centers, key=lambda j: (pending & near[j]).bit_count())
        best.append(c)
        pending &= ~near[c]
    seen = {}

    def search(todo, chosen):
        nonlocal best
        if len(best) == lower or len(chosen) >= len(best):
            return
        if not todo:
            best = chosen
            return
        if seen.get(todo, n + 1) <= len(chosen):
            return
        seen[todo] = len(chosen)
        # Rows with disjoint candidate sets must consume separate centers.
        disjoint, need, target = 0, 0, None
        for i in order:
            if (todo >> i) & 1 and not disjoint & options[i]:
                if target is None:
                    target = i
                disjoint |= options[i]
                need += 1
        if len(chosen) + need >= len(best):
            return
        for c in sorted(_indices(options[target]), key=lambda j: -(todo & near[j]).bit_count()):
            search(todo & ~near[c], chosen + [c])

    search(all_rows, [])
    return best


def solve(prob, eps):
    """Return exact code sizes and witnesses for a rows-by-questions probability table.

    'color' assigns each row one symbol in range(k). Each reader entry is the
    midpoint of the corresponding color's min and max for that question.
    'rep' lists r original row indices. Assign each row to any listed center
    within sup distance eps. Indices start at zero. The two codebooks are
    separate optima and do not have to induce the same partition.
    """
    adj, near = _relations(prob, eps)
    clique = _clique(adj)
    k, color = _color(adj, clique)
    # Each radius-eps ball is independent in the strict >2 eps conflict graph.
    rep = _cover(near, k)
    assert set(color) == set(range(k)) and len(clique) <= k <= len(rep)
    assert all(color[i] != color[j] for i, row in enumerate(adj) for j in _indices(row))
    assert all((adj[i] >> j) & 1 for i, j in combinations(clique, 2))
    assert all(any((row >> c) & 1 for c in rep) for row in near)
    return dict(k=k, color=color, r=len(rep), rep=rep, clique=clique)


def _test():
    """Compare with independent enumeration of functions and subsets."""
    from random import Random

    def check(p, eps):
        s = solve(p, eps)
        rows = range(len(p))
        d = [[max(abs(x - y) for x, y in zip(a, b)) for b in p] for a in p]
        edges = [(i, j) for i, j in combinations(rows, 2) if d[i][j] > 2 * eps]
        k = next(k for k in range(1, len(p) + 1) if any(
            all(f[i] != f[j] for i, j in edges) for f in product(range(k), repeat=len(p))))
        r = next(r for r in range(1, len(p) + 1) if any(
            all(min(row[i] for i in subset) <= eps for row in d) for subset in combinations(rows, r)))
        assert (k, r) == (s['k'], s['r']), (p, eps, s)
        assert all(s['color'][i] != s['color'][j] for i, j in edges)
        assert all(min(row[i] for i in s['rep']) <= eps for row in d)
        assert all(d[i][j] > 2 * eps for i, j in combinations(s['clique'], 2))

    graphs = 0
    for n in range(1, 6):
        pairs = list(combinations(range(n), 2))
        for bits in range(1 << len(pairs)):
            p = [[0 if i == j else .5 for j in range(n)] for i in range(n)]
            for idx in _indices(bits):
                i, j = pairs[idx]
                p[i][j] = p[j][i] = 1
            # At 1/4, the conflict graph is exactly the enumerated graph.
            # At 1/2, the ball neighborhoods give its reflexive complement.
            check(p, .25)
            check(p, .5)
            graphs += 1
    rng = Random(1222)
    for _ in range(128):
        width = rng.randrange(1, 6)
        check([[rng.randrange(17) / 16 for _ in range(width)] for _ in range(rng.randrange(1, 7))],
              rng.randrange(9) / 16)
    check([[0], [.5], [1]], .25)
    check([[0], [0], [.5], [.5], [1]], 0)
    assert solve([[0], [.5]], .25)['k'] == 1
    assert solve([[0], [.5000000000000001]], .25)['k'] == 2
    print(f"Passed all {graphs} labeled simple graphs through five vertices at two radii,"
          " 128 seeded tables and threshold tests.")


if __name__ == "__main__":
    _test()
