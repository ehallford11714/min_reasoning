"""Independent audits of paid revelation and complete or partial merging.

Run from the archive root after waiting.py and merges.py. Standard library
only. Recreates the action values directly from the recorded probabilities,
without importing the experiment, its policy code or any model.
"""
import argparse
import csv
import itertools
import math
from fractions import Fraction as F
from pathlib import Path

MODELS = ('qwen', 'smol')
TASKS = ('delay', 'alias', 'walk')
J = range(4)
HISTORIES = range(64)
FEE = .005
TIE = 1e-12


def records(path, fields, models=None):
    result = {}
    with path.open(encoding='utf-8', newline='') as f:
        for line, row in enumerate(csv.DictReader(f), 2):
            if models is not None and row['model'] not in models:
                if row['model'] not in MODELS:
                    raise ValueError(f'Unexpected model at {path}:{line}')
                continue
            key = tuple(row[c] if c in ('model', 'task') else int(row[c]) for c in fields)
            if key in result:
                raise ValueError(f'Duplicate row {key} at {path}:{line}')
            result[key] = row
    return result


def compare(rows, index, expected, tol):
    row = rows.pop(index)
    for field, x in expected.items():
        v = float(row[field])
        if not math.isclose(v, float(x), rel_tol=0, abs_tol=tol):
            raise ValueError(f'{index} {field}: got {v}, expected {x}')


def probability_tables(folder):
    raw = {}
    indices = set(itertools.product(HISTORIES, range(-1,4), J))
    for name, tasks in [('direct', ('direct',)), ('future', TASKS)]:
        src = records(folder/(name+'.csv'), ('i', 'a', 'j'))
        if src.keys() != indices:
            raise ValueError(f'Invalid coverage in {folder}/{name}.csv')
        for task in tasks:
            field = 'p' if task == 'direct' else task
            table = {key: float(row[field]) for key, row in src.items()}
            if not all(0 <= p <= 1 for p in table.values()):
                raise ValueError(f'Invalid probability in {folder}/{name}.csv')
            raw[task] = table
    # Use the frozen direct table twice to update the address. The third
    # lookup supplies the forecast. Each action determines its own route.
    routed = {}
    for i, a, start in indices:
        target = start
        for _ in range(2):
            target = (2*target + int(raw['direct'][i,a,target] > .5)) % 4
        routed[i,a,start] = raw['direct'][i,a,target]
    raw['routed'] = routed
    return raw


def costs(v, i):
    return [[abs(v[i,a,j] - v[i,-1,j]) for a in J] for j in J]


def choose(x, y, priority):
    """Enumerate all five stopping plans in the two-level binary tree.

    x determines choices and y scores the selected actions. Every node's
    values below are weighted by the unconditional probability of reaching it.
    """
    w = [.7 if j == priority else .1 for j in J]

    def node(addresses):
        mass = math.fsum(w[j] for j in addresses)
        estimates = [math.fsum(w[j]*x[j][a] for j in addresses) for a in J]
        m = min(estimates)
        take = [a for a in J if estimates[a]-m <= TIE*mass]
        observed = math.fsum(w[j]*y[j][a] for j in addresses for a in take)/len(take)
        return mass, m, observed

    _, initial, immediate = node(J)
    halves = [(0,1), (2,3)]
    branches = [node(group) for group in halves]
    leaves = [node([j]) for j in J]
    plans = {}
    for paid in itertools.product((False, True), repeat=2):
        groups = []
        steps = 1.
        for half, buy in enumerate(paid):
            if buy:
                steps += branches[half][0]
                groups.extend(leaves[j] for j in halves[half])
            else:
                groups.append(branches[half])
        forecast = math.fsum(g[1] for g in groups)
        realized = math.fsum(g[2] for g in groups)
        plans[paid] = forecast + steps*FEE, steps, realized + steps*FEE, (initial-forecast)/steps

    base = plans[False,False][0]
    gain = initial + FEE - base
    ceiling = max(v[3] for v in plans.values())
    if initial - min(v[0] for v in plans.values()) <= TIE:
        return gain, ceiling, 0, 0., immediate, immediate
    # Resolve branch indifference by stopping at the first bit. Account for
    # the branch mass when comparing differences to the conditional tolerance.
    chosen = (base - plans[True,False][0] > branches[0][0]*TIE,
              base - plans[False,True][0] > branches[1][0]*TIE)
    _, steps, bill, _ = plans[chosen]
    return gain, ceiling, 1, steps, bill, immediate


def check_waiting(key, raw, rows):
    n = 0
    for t, i in itertools.product(TASKS, HISTORIES):
        y = costs(raw[t], i)
        x = costs(raw['routed' if t == 'walk' else 'direct'], i)
        for h in J:
            g, c, wait, _, bill, initial = choose(y, y, h)
            _, p, act, steps, charged, now = choose(x, y, h)
            answer = dict(fee=FEE, gain=g, ceiling=c, predict_ceiling=p,
                          should_wait=wait, did_wait=act, predicted_immediate=now,
                          oracle_immediate=initial, steps=steps, actual=charged,
                          oracle=bill, regret=charged-bill)
            compare(rows, (key,t,i,h), answer, 1e-11)
            n += 1
    return n


def check_merges(key, raw, rows):
    n = 0
    for t, a, i, j in itertools.product(('direct', *TASKS), J, HISTORIES, J):
        mask = 8 >> a
        if i & mask:
            continue
        k = i ^ mask
        v = raw[t]
        x, y, r, s = map(F, (v[i,-1,j], v[k,-1,j], v[i,a,j], v[k,a,j]))
        d = abs(r-s)
        # Independent vertex enumeration over the probability square. Split
        # at u=x and v=y to make the absolute loss affine on each cell. Each
        # vertex is at the box edges, a split line or its intersection with
        # u-v=+d or -d. Include all such coordinates, then test admissibility.
        knots = {F(0), F(1), x, y}
        coordinates = {q+b for q in knots for b in (0, d, -d) if 0 <= q+b <= 1}
        complete = min((abs(x-b)+abs(y-b))/2 for b in knots)
        partial = min((abs(x-u)+abs(y-v))/2 for u in coordinates for v in coordinates
                      if abs(u-v) <= d)
        paid = (abs(x-r)+abs(y-s))/2
        values = dict(layout=i//16, i1=k, intact_gap=abs(x-y), retained_gap=d,
                      merge_cost=complete, partial_floor=partial,
                      signed_floor=abs((x-r)-(y-s))/2, deletion_cost=paid,
                      excess=paid-partial, distinct=int(r != s),
                      above05=int(d > F(1,20)), digit_flip=int((r>.5) != (s>.5)),
                      below_merge=int(paid < complete))
        compare(rows, (key,t,a+1,i,j), values, 0.)
        n += 1
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results/forget'))
    parser.add_argument('--model', choices=MODELS, help='Audit only one checkpoint')
    args = parser.parse_args()
    models = (args.model,) if args.model else MODELS
    waits = records(args.root/'waiting.csv', ('model','task','i','priority'), models)
    merges = records(args.root/'merges.csv', ('model','task','block','i0','start'), models)
    for model in models:
        raw = probability_tables(args.root/model)
        w = check_waiting(model, raw, waits)
        m = check_merges(model, raw, merges)
        print(f'PASS {model}: {w} timing decisions, {m} exact pair comparisons')
    if waits or merges:
        raise ValueError('Unexpected rows beyond the required design')


if __name__ == '__main__':
    main()
