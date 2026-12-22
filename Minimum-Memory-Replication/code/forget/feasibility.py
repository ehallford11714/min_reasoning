"""Post hoc decomposition of the optional deletion results in Section 35.

Run from the archive root after analyze.py. Check all four candidates for
each decision, then reconcile the action counts with the original risk table.
An unattainable threshold is specific to this action menu and demand law.
"""
import csv
from pathlib import Path
from collections import defaultdict
from statistics import mean

BASE = Path('results/forget')
TOL = 1e-12
LIMIT = 0.05

def rows(name):
    with (BASE/name).open(newline='') as f:
        yield from csv.DictReader(f)

def main():
    groups=defaultdict(dict)
    for x in rows('forecasts-evaluated.csv'):
        key=(x['model'],x['task'],int(x['i']),int(x['priority']))
        block=int(x['a'])
        assert block not in groups[key]
        groups[key][block]=(float(x['forecast']),float(x['actual']))
    assert len(groups)==1536
    original={(x['model'],x['task']):x for x in rows('risk.csv')}
    cases=defaultdict(list)
    for (model,task,i,priority),menu in groups.items():
        assert set(menu)==set(range(4))
        best_est=min(f for f,_ in menu.values())
        selected=[(f,d) for f,d in menu.values() if f-best_est<=TOL]
        allow=mean(f for f,d in selected)<=LIMIT
        passes=mean(d for f,d in selected)<=LIMIT
        feasible=any(d<=LIMIT for f,d in menu.values())
        assert not passes or feasible
        cases[model,task].append(dict(approved=allow,success=allow and passes,
            selection=allow and not passes and feasible,
            no_candidate=allow and not feasible,feasible=feasible,
            missed=not allow and feasible))
    def count(subset):
        out={k:sum(x[k] for x in subset) for k in subset[0]}
        out['n']=len(subset)
        out['failed']=out['selection']+out['no_candidate']
        assert out['approved']==out['success']+out['failed']
        assert out['feasible']==out['success']+out['selection']+out['missed']
        return out
    records=[]
    table=[]
    for task in ('delay','alias','walk'):
        allrows=[]
        for model in ('qwen','smol'):
            subset=cases[model,task]
            assert len(subset)==256
            allrows+=subset
            c=count(subset)
            prior=original[model,task]
            for ours,theirs in [('approved','approved'),('failed','overshoot'),
                                ('feasible','can_delete'),('missed','false_refusal')]:
                assert c[ours]==int(prior[theirs])
            records.append(dict(model=model,task=task,**c))
        c=count(allrows)
        records.append(dict(model='pooled',task=task,**c))
        table.append([task.title(),c['feasible'],f"{100*c['feasible']/c['n']:.1f}"+r'\%',
                      c['approved'],c['failed'],c['selection'],c['no_candidate']])
        print('PASS',task,c)
    with (BASE/'feasibility.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)
    Path('paper/tables/feasibility.tex').write_text(''.join(
        ' & '.join(map(str,r))+r'\\'+'\n' for r in table))
if __name__=='__main__':
    main()
