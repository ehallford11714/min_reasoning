"""A fixed trace where an extra initial bit reduces total memory over time.

The last cut is a path, whose only two-color partition is by parity. If
either later cut uses one bit, no initial class may mix parities. The first
cut makes each parity a clique, so that five distinct initial codes are then
necessary. Starting with two bits forces at least two bits at all three cuts.

Run with the same dependencies as nested.py. No data files are required.
"""
from itertools import combinations, product

import numpy as np

from nested import solution


def partitions(n):
    """Every unlabeled partition of 0,...,n-1 exactly once."""
    if n == 0:
        yield ()
        return
    for blocks in partitions(n - 1):
        yield blocks + ((n - 1,),)
        for j, block in enumerate(blocks):
            yield blocks[:j] + (block + (n - 1,),) + blocks[j + 1:]


def self_test():
    edges = [[(0, 2), (0, 4), (2, 4), (1, 3)], [],
             [(0, 1), (1, 2), (2, 3), (3, 4)]]
    scores = np.full((5, 3, 4), 0.5)
    for t, pairs in enumerate(edges):
        for q, (i, j) in enumerate(pairs):
            scores[i, t, q], scores[j, t, q] = 0, 1
    result = solution(scores, 0.25)

    # Independent exhaustive check using only current edges at each cut.
    # With epsilon = 1/4, a difference of 1/2 is allowed and 1 is forbidden.
    all_parts = list(partitions(5))
    legal = [[p for p in all_parts if all(pair not in pairs for block in p
                                         for pair in combinations(block, 2))]
             for pairs in edges]
    costs = set()
    for layers in product(*legal):
        if all(any(set(block) <= set(parent) for parent in after)
               for before, after in zip(layers, layers[1:]) for block in before):
            costs.add(tuple((len(p) - 1).bit_length() for p in layers))
    best = min(costs, key=lambda b: (sum(b), b))
    two = min(sum(b) for b in costs if b[0] == 2)
    if (len(all_parts), result["chi"], result["lower"], best, two) != (
            52, [3, 2, 2], [2, 1, 1], (3, 1, 1), 6) or result["bits"] != best:
        raise AssertionError((result, costs))
    print(f"PASS minimum {best}, total {sum(best)}. A two-bit start costs at least {two}.")


if __name__ == "__main__":
    self_test()
