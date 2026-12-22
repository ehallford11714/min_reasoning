"""Independently audit branch coverage, calibration and held-out replay.

Run from the replication root with Python 3.11 or later. This script reads
only the released logs and uses the standard library. It checks the records
as data, without loading weights or asserting that the logits are genuine.
"""
import argparse
import csv
import itertools as it
import json
import math
import statistics
from fractions import Fraction
from pathlib import Path

ROOT = Path('results/dynamic')
LENGTH = (16, 20, 24, 28, 32)
MODE = ('chain', 'walk')
# Number of 64-vectors per cached token, counting keys and values.
VECTORS = {'check': 2*12*12, 'distil': 2*6*12, 'neo': 2*12*12,
           'smol': 2*30*3, 'qbase': 2*24*2}
MODELS = [m for m in VECTORS if m != 'check']
GRID = tuple(''.join(map(str, digits))
             for digits in it.product((4, 6, 8), repeat=5)
             if sum(t*b for t, b in zip(LENGTH, digits)) == 720)
LEAVES = GRID + ('44444', '88888', 'FFFF4', 'FFFF6', 'FFFF8', 'FFFFF')
TREE = {path[:d] for d in range(1, 6) for path in LEAVES}
NODES = {path[:d] for d in range(5) for path in GRID}
ACTIONS = {p: sorted({s[len(p)] for s in GRID if s.startswith(p)}) for p in NODES}
CAL = tuple((0, i) for i in range(16))
TEST = tuple(it.product((1, 2, 3), range(16)))


def require(ok, *details):
    if not ok:
        raise ValueError('Audit failed: ' + repr(details))


def near(a, b):
    return math.isclose(float(a), float(b), abs_tol=1e-12, rel_tol=1e-12)


def size(m, depth, act):
    return VECTORS[m] * LENGTH[depth] * (256 if act == 'F' else 8*(int(act)+1))


def read(m):
    folder = ROOT / m
    require((folder / 'complete').is_file(), m, 'missing completion marker')
    cases = CAL if m == 'check' else CAL + TEST
    probs = {mode: {x: {} for x in cases} for mode in MODE}
    feat = {mode: {x: {} for x in cases} for mode in MODE}
    addresses, times = {}, {}
    with (folder / 'branches.csv').open(newline='') as fp:
        for z in csv.DictReader(fp):
            mode = z['mode']
            x = int(z['layout']), int(z['row'])
            k = int(z['step'])
            s = z['path']
            node = (m, mode, x, s)
            require(mode in MODE and x in cases and s in TREE and k == len(s)-1,
                    node, k, 'unknown branch')
            require(s not in probs[mode][x], node, 'duplicate')
            require(int(z['batch']) == len(cases), node, 'batch')
            require(int(z['bytes']) == size(m, k, s[-1]), node, 'bytes')
            dt = tuple(float(z[u]) for u in ('pack_s','unpack_s','step_s'))
            require(all(math.isfinite(v) and v >= 0 for v in dt) and
                    times.setdefault((mode,s),dt) == dt, node, 'batch timing')
            require((mode == 'walk') == (z['other'] == ''), node, 'probe count')
            v = ((float(z['main']), float(z['other'])) if mode == 'chain'
                 else (float(z['main']),))
            require(all(0 <= a <= 1 for a in v), node, 'probability')
            probs[mode][x][s] = v
            # All siblings must receive the same measurements before acting.
            feature = float(z['feature'])
            require(math.isfinite(feature) and feature >= 0 and
                    feat[mode][x].setdefault(s[:-1], feature) == feature,
                    node, 'pre-action feature mismatch')
            addresses[mode, x, s] = int(z['address'])
    for mode, x in it.product(MODE, cases):
        require(set(probs[mode][x]) == TREE, m, mode, x, 'missing branches')
        require(feat['chain'][x][''] == feat['walk'][x][''], m, x, 'initial feature')
        for s in TREE:
            a = x[0]
            if mode == 'walk':
                for d in range(1, len(s)):
                    a = (2*a + int(probs[mode][x][s[:d]][0] > 0.5)) % 4
            require(addresses[mode, x, s] == a, m, mode, x, s, 'address')
    for s in GRID:
        require(sum(size(m,d,c) for d,c in enumerate(s)) == 6720*VECTORS[m],
                m,s,'budget')
    print(m, 'PASS', len(cases)*len(MODE)*len(TREE), 'branch records')
    return probs, feat


def loss(case, s):
    pair = zip(case[s], case['F'*len(s)])
    return statistics.fmean(abs(a-b) for a,b in pair)


def action(fitted, features, prefix):
    cut, choices = fitted[prefix]
    return choices[int(features[prefix] > cut)]


def validate_policy(m, mode, probs, features, published):
    # Enumerate each candidate next action. Simulate its full remaining
    # suffix under the already-fitted later decisions. No prediction labels
    # or held-out observations enter fitting.
    require(set(published) == NODES, m, mode, 'policy nodes')
    fitted = {}
    for p in sorted(NODES, key=len, reverse=True):
        cut = statistics.median(features[x][p] for x in CAL)
        # A cut one ULP away could change a strict comparison on a tied row.
        require(published[p]['cut'] == cut, m, mode, p, 'threshold')
        decisions = []
        for high in (False, True):
            ids = [x for x in CAL if (features[x][p] > cut) == high]
            if not ids:  # No calibration examples in this bin.
                ids = CAL
            objectives = []
            for choice in ACTIONS[p]:
                terms = []
                for x in ids:
                    s = p + choice
                    while True:
                        terms.append(loss(probs[x], s))
                        if len(s) == 5:
                            break
                        s += action(fitted, features[x], s)
                objectives.append((math.fsum(terms)/len(ids), choice))
            decisions.append(min(objectives)[1])
        require(list(map(str, published[p]['actions'])) == decisions,
                m, mode, p, 'actions', published[p]['actions'], decisions)
        fitted[p] = cut, decisions
    return fitted


def tree_count(s=''):
    """Number of distinct behaviors on all binary observation sequences."""
    if len(s) == 5:
        return 1
    counts = [tree_count(s+a) for a in ACTIONS[s]]
    # Equal actions share one continuation. Different actions give two
    # independent subtrees and two orders for the low/high bins.
    return sum(counts) + 2*sum(a*b for a, b in it.combinations(counts, 2))


def exhaustive(m, mode, probs, features, fitted):
    """Minimize calibration error over all policies with the published cuts.

    Simulate from the root for each calibration row. This accounts for
    the subset that reaches a given prefix. Ties count complete policies,
    including actions in bins never reached in a calibration rollout.
    """
    slots = [(p, high) for p in sorted(NODES) for high in (0, 1)]
    index = {slot: j for j, slot in enumerate(slots)}
    options = [ACTIONS[p] for p, _ in slots]
    chosen = tuple(fitted[p][1][high] for p, high in slots)
    n = math.prod(map(len, options))
    require(n == 20736 and sum(len(a) > 1 for a in options) == 12 and tree_count() == 841,
            m, mode, 'policy count')
    # Absolute probability errors are dyadic rationals in the binary
    # floats read from the CSV. Put all sums on a common integer scale
    # so comparison and tie counts have no rounding tolerance.
    def loss_sum(case, path):
        return sum(abs(Fraction(a)-Fraction(b)) for j in range(1, 6)
                   for a, b in zip(case[path[:j]], case['F'*j]))

    values = {(x, path): loss_sum(probs[x], path) for x in CAL for path in GRID}
    scale = math.lcm(*(v.denominator for v in values.values()))
    denominator = scale * len(CAL) * 5 * (2 if mode == 'chain' else 1)
    cases = []
    for x in CAL:
        lookup = {p: index[p, int(features[x][p] > fitted[p][0])] for p in NODES}
        costs = {path: int(scale*values[x, path]) for path in GRID}
        cases.append((lookup, costs))

    def total(actions):
        result = 0
        for lookup, costs in cases:
            s = ''
            for j in range(5):
                s += actions[lookup[s]]
            result += costs[s]
        return result

    # The 32 outputs (one per possible low/high sequence) identify the
    # behavior tree. An action in an unreachable prefix cannot affect it.
    def behavior(actions, s=''):
        if len(s) == 5:
            return s
        return tuple(behavior(actions, s + actions[index[s, bit]]) for bit in (0, 1))

    actual = total(chosen)
    best, minimizers = actual, []
    for actions in it.product(*options):
        v = total(actions)
        if v < best:
            best, minimizers = v, []
        if v == best:
            minimizers.append(actions)
    require(minimizers, m, mode, 'policy minimum')
    ntree = len({behavior(actions) for actions in minimizers})
    print(f'{m} {mode} ABCD policies={n} minimizers={len(minimizers)} trees={ntree}/{tree_count()} '
          f'fit={actual/denominator:.12g} min={best/denominator:.12g} '
          f'gap={(actual-best)/denominator:.12g} optimal={actual == best}')


def score(m, mode, x, case, path, step_rows):
    # Decode the uncompressed ledger independently of the predicted walk.
    layout, row = x
    digits = tuple(int(c) for c in format(row, '04b'))
    true_index = layout
    errors, matches, accuracy, payload = [], [], [], []
    first = 5
    fixes = breaks = 0
    adr = native_adr = layout
    for j, c in enumerate(path):
        s = path[:j+1]
        norms = case['F'*(j+1)]
        candidate = case[s]
        target = digits[true_index]
        if mode == 'walk':
            truth = (target,)
            true_index = (2*true_index + target) % 4
        else:
            truth = (target, digits[(layout+2) % 4])
        for a,b,t in zip(candidate, norms, truth):
            errors.append(abs(a-b))
            matches.append((a > 0.5) == (b > 0.5))
            accuracy.append((a > 0.5) == t)
            if not matches[-1]:
                fixes += int(accuracy[-1])
                breaks += int(not accuracy[-1])
                first = min(first, j)
        payload.append(size(m,j,c))
        rr = step_rows[j]
        expected = dict(mae=statistics.fmean(errors[-len(candidate):]),
                        agree=statistics.fmean(matches[-len(candidate):]),
                        correct=statistics.fmean(accuracy[-len(candidate):]),
                        same_address=int(adr==native_adr), same_history=int(first>=j),
                        peakbytes=payload[-1], first_change=int(first==j),
                        margin=min(abs(a-0.5) for a in norms))
        require(rr['path']==path and rr['precision']==c,m,mode,x,path,j,'step ID')
        for key,value in expected.items():
            require(near(rr[key],value),m,mode,x,path,j,key,rr[key],value)
        if mode == 'walk':
            adr = (2*adr + int(candidate[0]>0.5)) % 4
            native_adr = (2*native_adr + int(norms[0]>0.5)) % 4
    return dict(mae=statistics.fmean(errors), agree=statistics.fmean(matches),
                correct=statistics.fmean(accuracy), exact=int(all(matches)),
                solved=int(all(accuracy)), first=first, peak=max(payload),
                total=sum(payload), final=loss(case,path), largest=max(errors),
                fixes=fixes, breaks=breaks)


def path_error(case, path):
    return math.fsum(loss(case, path[:j]) for j in range(1,6))


def verify(m, probs, features, policies, rows, steps, enumerate_policies=False):
    require(set(policies) == set(MODE), m, 'unexpected policy modes')
    steps_by_key = {}
    for z in steps:
        key = m,z['mode'],(int(z['layout']),int(z['row'])),z['arm']
        j = int(z['step'])
        group = steps_by_key.setdefault(key,{})
        require(j in range(5) and j not in group,key,'step',j)
        group[j]=z
    require(len(steps)==len(rows)*5,m,'unexpected step count')
    best = {mode:min(GRID, key=lambda s: math.fsum(path_error(probs[mode][x],s)
                                                for x in CAL)) for mode in MODE}
    fitted = {mode: validate_policy(m, mode, probs[mode], features[mode], policies[mode])
              for mode in MODE}
    seen = {(mode,x):set() for mode in MODE for x in TEST}
    for z in rows:
        mode = z['mode']
        x = int(z['layout']), int(z['row'])
        arm, s = z['arm'], z['path']
        key = m,mode,x,arm
        require((mode,x) in seen and arm not in seen[mode,x], key, 'duplicate or unknown')
        seen[mode,x].add(arm)
        if arm == 'adaptive':
            path = ''
            while len(path) < 5:
                path += action(fitted[mode], features[mode][x], path)
            require(path == s and path in GRID, key,'adaptive mismatch',s,path)
        elif arm == 'calbest':
            require(best[mode] == s, key, 'calibration schedule',s,best[mode])
        elif arm == 'oracle':
            oracle = min(GRID, key=lambda path: path_error(probs[mode][x],path))
            require(s == oracle, key, 'oracle schedule',s,oracle)
        else:
            require(arm == s and arm in LEAVES, key, 'schedule mismatch')
        for field, expected in score(m,mode,x,probs[mode][x],s,steps_by_key[key]).items():
            actual = {'True':1,'False':0}.get(z[field],z[field])
            require(near(actual,expected),key,field,actual,expected)
    require(all(group == set(LEAVES) | {'adaptive','calbest','oracle'} for group in seen.values()),
            m,'missing arms')
    print(m,'PASS',2*len(NODES),'median splits,',4*len(NODES),'bin decisions,',
          len(rows),'paths and',len(steps),'steps with all metrics')
    if enumerate_policies:
        for mode in MODE:
            exhaustive(m, mode, probs[mode], features[mode], fitted[mode])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument('--raw', action='store_true', help='Validate branches only')
    options.add_argument('--exhaustive', action='store_true',
                         help='Also enumerate all fixed-cut policies on calibration rows')
    parser.add_argument('models',nargs='*',help='Model keys, default all four evaluations')
    args = parser.parse_args()
    require(len(GRID)==9 and len(TREE)==49, 'schedule enumeration')
    selected = args.models or MODELS
    if not args.raw:
        pub = json.loads((ROOT / 'policies.json').read_text())
        with (ROOT / 'paths.csv').open(newline='') as fp:
            rows = list(csv.DictReader(fp))
        with (ROOT / 'steps.csv').open(newline='') as fp:
            steps = list(csv.DictReader(fp))
        if not args.models:
            require(set(pub) == set(MODELS),'unexpected policy model')
            require({z['model'] for z in steps} == set(MODELS),'unexpected step model')
            require({z['model'] for z in rows} == set(MODELS),'unexpected model')
    for m in selected:
        probs, feat = read(m)
        if not args.raw and m != 'check':
            verify(m, probs, feat, pub[m], [z for z in rows if z['model'] == m],
                   [z for z in steps if z['model'] == m], args.exhaustive)


if __name__ == '__main__':
    main()
