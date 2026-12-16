"""Independent exact-integer check of Proposition 6. Python 3, standard library only."""
from itertools import combinations
from pathlib import Path
import csv

def check(pool, a, b):
    # lambda=a/b, with b=0 for exact calibration.
    n=len(pool)
    def score(s):
        # Positive multiple of the objective at fixed k, no floating point.
        return (a+b*len(s))*sum(x*x for x in s)-b*sum(s)**2
    best={k:max(map(score,combinations(pool,k))) for k in range(1,n+1)}
    states={()}
    visited=0
    for k in range(1,n+1):
        nxt=set()
        for s in states:
            left=sorted(set(pool)-set(s))
            if not s:
                choices=[x for x in left if abs(x)==max(map(abs,left))]
            else:
                dist=lambda x:abs((a+b*len(s))*x-b*sum(s))
                choices=[x for x in left if dist(x)==max(map(dist,left))]
            for x in choices:
                t=tuple(sorted(s+(x,)))
                if score(t)!=best[k]:raise AssertionError((pool,a,b,t,best[k]))
                nxt.add(t)
        states=nxt
        visited+=len(states)
    return visited

if __name__=='__main__':
    rows=[]
    for a,b in [(0,1),(1,4),(1,1),(4,1),(1,0)]:
        total=prefix=cases=0
        for n in range(2,9):
            for pool in combinations(range(-5,6),n):
                prefix+=check(pool,a,b)
                total+=1
                cases+=n
        rows.append((a,b,total,cases,prefix))
    print(rows)
    print('Pool-budget-calibration cases:',sum(r[3] for r in rows))
    with Path(__file__).with_name('prefix_checks.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['lambda_num','lambda_den_zero_means_known','pools','budget_cases','reachable_prefix_sets'])
        writer.writerows(rows)
