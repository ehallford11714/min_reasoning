"""Rebuild the five core policies independently from the recorded probabilities.

From the archive root run python code/forget/audit.py, or add --self-test for
a deterministic artificial example. No model, array library or study code is
imported. This audits the tabulation and the action rule, not the neural logits.
"""
import argparse
import csv
import math
from pathlib import Path

MODELS = ('qwen', 'smol')
TASKS = ('delay', 'alias', 'walk')
POLICIES = ('predict', 'random', 'oracle', 'probe', 'attention')
SLOTS = range(4)
ACTIONS = range(-1, 4)
TRIALS = range(64)
TOL = 1e-8


def columns(path, fields):
    table = {}
    with path.open(encoding='utf-8', newline='') as source:
        for line, row in enumerate(csv.DictReader(source), 2):
            key = tuple(int(row[f]) if f in ('i', 'priority', 'a', 'j') else row[f]
                        for f in fields)
            if key in table:
                raise ValueError(f'{path}, line {line}: duplicate key {key}')
            table[key] = row
    return table


def close(x, y, label):
    if not math.isclose(float(x), float(y), rel_tol=0, abs_tol=TOL):
        raise ValueError(f'{label}: got {x}, expected {y}')


def probability(row, key):
    x = float(row[key])
    if not 0 <= x <= 1:
        raise ValueError(f'Invalid {key} in {row}')
    return x


def attention_score(row, key):
    # Attention is summed across several heads and can exceed one.
    x = float(row[key])
    if not math.isfinite(x) or x < 0:
        raise ValueError(f'Invalid {key} in {row}')
    return x


def move(j, prob):
    return (2*j + int(prob > .5)) % 4


def true_digit(i, j, walk):
    # Read MSB first, independently of all controller and model predictions.
    digits = tuple((i >> (3-s)) & 1 for s in SLOTS)
    if walk:
        for _ in range(2):
            j = (2*j + digits[j]) % 4
    return digits[j]


def weighted(values, priority):
    return math.fsum((7 if j == priority else 1) * values[j] for j in SLOTS) / 10


def winners(scores):
    low = min(scores)
    return [a for a in SLOTS if scores[a] - low <= 1e-12]


def audit(model, direct, forecasts, future, summary):
    full = {(i, a, j) for i in TRIALS for a in ACTIONS for j in SLOTS}
    scores = {(i, h, a) for i in TRIALS for h in SLOTS for a in SLOTS}
    for key, records, expected in [('direct', direct, full), ('future', future, full),
                                   ('forecasts', forecasts, scores)]:
        if records.keys() != expected:
            bad = next(iter(set(records) ^ expected))
            raise ValueError(f'{model} {key}: missing or unexpected record {bad}')
    accum = {(task, policy): [[], [], []] for task in TASKS for policy in POLICIES}
    for i in TRIALS:
        raw = [[probability(direct[i, a, j], 'p') for j in SLOTS] for a in ACTIONS]
        # Key rows by action rather than relying on file order.
        p = dict(zip(ACTIONS, raw))
        routed = {a: [p[a][move(k, p[a][k])] for k in
                       (move(j, p[a][j]) for j in SLOTS)] for a in ACTIONS}
        attention = [[attention_score(direct[i, -1, j], f'att{a}') for j in SLOTS]
                     for a in SLOTS]
        for a in ACTIONS:
            for j in SLOTS:
                f = future[i, a, j]
                j1 = move(j, probability(f, 'delay'))
                j2 = move(j1, probability(f, 'second'))
                if (j1, j2) != (int(f['j1']), int(f['j2'])):
                    raise ValueError(f'{model}: incorrect walk addresses at {(i,a,j)}')
        for h in SLOTS:
            est = {}
            for label, table in [('direct', p), ('walk', routed)]:
                est[label] = [weighted([abs(table[a][j] - table[-1][j]) for j in SLOTS], h)
                              for a in SLOTS]
                for a, cost in enumerate(est[label]):
                    close(forecasts[i,h,a][label], cost, (model, i, h, a, label))
            for task in TASKS:
                # The same action must serve every possible start. Compute
                # losses for all starts before selecting the hindsight action.
                loss = []
                for a in SLOTS:
                    values = [[], [], []]
                    for j in SLOTS:
                        pred = probability(future[i,a,j], task)
                        ref = probability(future[i,-1,j], task)
                        gold = true_digit(i, j, task == 'walk')
                        values[0].append(abs(pred - ref))
                        values[1].append(int((pred > .5) != (ref > .5)))
                        values[2].append(int((pred > .5) == gold))
                    loss.append([weighted(v, h) for v in values])
                picks = {
                    'predict': winners(est['walk' if task == 'walk' else 'direct']),
                    'random': SLOTS,
                    'oracle': winners([z[0] for z in loss]),
                    'probe': winners(est['direct']),
                    'attention': winners([weighted(v, h) for v in attention]),
                }
                for pol, chosen in picks.items():
                    for r in range(3):
                        accum[task, pol][r].append(math.fsum(loss[a][r] for a in chosen)
                                                   / len(chosen))
    for (task, policy), metrics in accum.items():
        label = model, task, policy
        for name, v in zip(('mae', 'flip', 'accuracy'), metrics):
            if len(v) != 256:
                raise ValueError(f'Incomplete aggregation for {label}')
            close(summary[label][name], math.fsum(v)/256, (label, name))
    print(f'PASS {model}: {len(full)} direct records, {len(full)} two-step routes, '
          f'{2*len(scores)} forecasts, {3*len(accum)} summary metrics')


def self_test():
    # Intact returns .25. Deletion raises the matching address to .75.
    # Alias rotates that address. After two direct updates the four deleted
    # blocks affect starts {1,3}, {}, {2}, {3} respectively. The true walk
    # returns a one on 4, 8, 8, 12 of the 16 patterns for starts 0,1,2,3.
    direct, forecasts, future, summary = {}, {}, {}, {}
    masks = ({1,3}, set(), {2}, {3}, set())
    for i in TRIALS:
        for a in ACTIONS:
            for j in SLOTS:
                d = .75 if a == j else .25
                direct[i,a,j] = {'p': d, **{f'att{s}': 0 if s == j else 4 for s in SLOTS}}
                k = (2*j + (a == j)) % 4
                m = (2*k + (a == k)) % 4
                future[i,a,j] = dict(delay=d, alias=.75 if a >= 0 and j == (a+1)%4 else .25,
                                     second=.75 if a == k else .25,
                                     walk=.75 if j in masks[a] else .25, j1=k, j2=m)
                if a >= 0:
                    forecasts[i,j,a] = dict(direct=.35 if j == a else .05,
                        walk=.05*len(masks[a]) + .3*(j in masks[a]))
    for task, flips, accuracies in [
        ('delay', (.1, .25, .1, .1, .7), (.5,)*5),
        ('alias', (.3, .25, .1, .3, .1), (.5,)*5),
        ('walk', (0, .25, 0, .2, .4), (.5, .5625, .5, .55, .6))]:
        for name, q, acc in zip(POLICIES, flips, accuracies):
            summary['synthetic',task,name] = dict(mae=.5*q, flip=q, accuracy=acc)
    audit('synthetic', direct, forecasts, future, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--root', type=Path, default=Path('results/forget'))
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    summary = columns(args.root/'summary.csv', ('model','task','policy'))
    for model in MODELS:
        folder = args.root/model
        audit(model, columns(folder/'direct.csv', ('i','a','j')),
              columns(folder/'forecasts.csv', ('i','priority','a')),
              columns(folder/'future.csv', ('i','a','j')), summary)


if __name__ == '__main__':
    main()
