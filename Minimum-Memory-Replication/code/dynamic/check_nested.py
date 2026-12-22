"""Certify the archived fixed-trace optima from branches.csv with Python alone.

Run from the replication root. This checker never loads weights or the solver.
It requires the simultaneous per-cut lower bounds to be tight. For a new data
set where they are incompatible, it stops rather than claiming optimality.
"""
import csv
import json
from fractions import Fraction
from functools import cache
from itertools import combinations, product
from pathlib import Path

ROOT = Path("results/dynamic")
MODELS = ("distil", "neo", "smol", "qbase")
MODES = ("chain", "walk")
ROWS, CUTS, LAYOUTS = range(16), range(5), range(1, 4)


def require(ok, where):
    if not ok:
        raise ValueError(f"Failed certificate at {where}")


def traces(model):
    data = {}
    with (ROOT / model / "branches.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            mode, layout = row["mode"], int(row["layout"])
            i, t = int(row["row"]), int(row["step"])
            if not layout or row["path"] != "F" * (t + 1):
                continue
            key = mode, layout, i, t
            require(key not in data and (mode == "chain") == bool(row["other"]), key)
            # Recover each round-tripped floating point number exactly.
            p = tuple(Fraction(float(x)) for x in (row["main"], row["other"]) if x)
            require(row["main"] and all(0 <= x <= 1 for x in p), key)
            data[key] = p
    require(set(data) == set(product(MODES, LAYOUTS, ROWS, CUTS)), model)
    return data


def chromatic(adj):
    """Exact set-cover DP, independent of the solver's coloring search.

    List all independent sets together with their closed neighborhoods.
    A set is maximal iff its neighborhood covers every vertex. Covering by
    maximal sets costs exactly chi, since overlaps can be assigned arbitrarily.
    """
    full = (1 << len(adj)) - 1
    sets = [(0, 0)]
    for i, neighbors in enumerate(adj):
        bit = 1 << i
        sets += [(s | bit, seen | neighbors | bit) for s, seen in sets if not seen & bit]
    maximal = [s for s, seen in sets if seen == full]

    @cache
    def cover(left):
        if not left:
            return 0
        pivot = left & -left
        return 1 + min(cover(left & ~s) for s in maximal if s & pivot)

    return cover(full)


def check_case(key, record, data):
    model, mode, layout, eps = key
    tol = Fraction(eps)
    require(all(len(record[k]) == len(CUTS)
                for k in ("bits", "blocks", "cliques", "chi", "lower")), key)
    adj = [0] * len(ROWS)
    certified = True
    successor = [0] * len(ROWS)
    for t in reversed(CUTS):
        here = key, t
        scores = [data[mode, layout, i, t] for i in ROWS]
        # With no fresh input, sharing a symbol forces a shared entire suffix.
        for i, j in combinations(ROWS, 2):
            if any(abs(x - y) > 2 * tol for x, y in zip(scores[i], scores[j])):
                adj[i] |= 1 << j
                adj[j] |= 1 << i
        chi = chromatic(adj)
        bits = (chi - 1).bit_length()
        require(record["chi"][t] == chi and record["lower"][t] == bits, here)
        clique = record["cliques"][t]
        require(clique and all(i in ROWS for i in clique) and
                all(adj[i] & (1 << j) for i, j in combinations(clique, 2)), here)
        certified &= (len(clique) - 1).bit_length() == bits
        require(record["bits"][t] == bits, (here, "independent bound not attained"))
        blocks = record["blocks"][t]
        require(len(blocks) <= 2 ** bits and all(blocks) and
                sorted(i for block in blocks for i in block) == list(ROWS), here)
        current = [None] * len(ROWS)
        for label, block in enumerate(blocks):
            require(len({successor[i] for i in block}) == 1, (here, "split"))
            for values in zip(*(scores[i] for i in block)):
                midpoint = (min(values) + max(values)) / 2
                require(all(abs(v - midpoint) <= tol for v in values), (here, "reader"))
            for i in block:
                current[i] = label
        successor = current
    b = record["bits"]
    return dict(lower=sum(b), minimum=sum(b), hold=len(CUTS) * b[0],
                clique_cert=int(certified), **{f"b{t}": b[t] for t in CUTS})


def main():
    raw = {m: traces(m) for m in MODELS}
    expected = set(product(MODELS, MODES, LAYOUTS, (0., .05)))
    checked = {}
    for r in json.loads((ROOT / "nested.json").read_text()):
        key = r["model"], r["mode"], r["layout"], r["eps"]
        require(key in expected and key not in checked, key)
        checked[key] = check_case(key, r, raw[key[0]])
    require(set(checked) == expected, "JSON coverage")
    with (ROOT / "nested.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            key = r["model"], r["mode"], int(r["layout"]), float(r["eps"])
            require(key in expected and all(int(r[k]) == v for k, v in checked[key].items()), key)
            expected.remove(key)
    require(not expected, "CSV coverage")
    print(f"PASS {len(checked)} nested schedules, {len(checked) * len(CUTS)} exact cut costs.")


if __name__ == "__main__":
    main()
