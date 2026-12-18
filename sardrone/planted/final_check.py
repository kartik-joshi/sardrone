"""Checks on the final test made AFTER its result was known: is it only person size, and where is the gain?

    python -m sardrone.planted.final_check

`size` is a logistic line from log person size to "found", fitted on the labelled people of the known places.
"""

import collections

import numpy as np

from sardrone.planted import final as F
from sardrone.planted import flights as f

rng = np.random.default_rng(0)


def size(b):
    return max(b[2] - b[0], b[3] - b[1])


def fit(x,y):  # logistic, light ridge on the slope
    X=np.c_[np.ones_like(x),x]; w=np.zeros(2); R=np.diag([1e-6,1.0])
    for _ in range(50):
        p=1/(1+np.exp(-X@w)); H=X.T@(X*(p*(1-p))[:,None])+R; w=w-np.linalg.solve(H,X.T@(p-y)+R@w)
    return w


def main():
    for other in (False,True):
        rows=[]
        for d in F.DETECTORS:
            s=F.both(d); base={r['unit']:r for r in F.cases(d,other)}
            for u,r in base.items():
                homes=[h for h in s.units if (d,h) not in f.TRAINED_ON and not(other and F.drone(h)==F.drone(u))]
                X=np.concatenate([[np.log(size(a['box'])/60) for a,_ in s.by[h,'real']] for h in homes]); Y=np.concatenate([s.real(h,F.CUT) for h in homes])
                W=fit(X,Y); med=np.median([size(a['box']) for a,_ in s.by[u,'real']])
                sz=100/(1+np.exp(-(W[0]+W[1]*np.log(med/60))))
                t=r['truth']
                rr=dict(r,size=sz-t,avg=(r['planted']+sz-t)/2, half=(r['home']+r['planted'])/2)
                v=s.real(u,F.CUT)
                for n in (5,10,20,40): rr[f'c{n}']=100*np.mean([abs(rng.choice(v,n).mean()-v.mean()) for _ in range(300)])
                rr['n']=len(v); rows.append(rr)
        print('\nother drone only' if other else '\nall known', len(rows))
        print({k:round(float(np.mean([abs(r[k]) for r in rows])),1) for k in ('home','size','scores','planted','shift','half','avg','c5','c10','c20','c40')})
        def g(a,b,R):
            by=collections.defaultdict(list)
            for r in R: by[r['unit']].append(abs(r[a])-abs(r[b]))
            N=list(by); q=[np.mean(sum((by[N[i]] for i in rng.integers(len(N),size=len(N))),[])) for _ in range(2000)]
            return [round(float(x),1) for x in (np.mean(sum(by.values(),[])),*np.percentile(q,(2.5,97.5)))]
        for a,b in (('home','shift'),('home','planted'),('size','shift'),('size','planted'),('home','size'),('scores','planted')): print(a,'minus',b,g(a,b,rows))
        for key in ('drone','detector'):
            G=collections.defaultdict(list)
            for r in rows: G[F.drone(r['unit']) if key=='drone' else r['detector']].append(r)
            print(key,{k:(len(R),*(round(float(np.mean([abs(r[m]) for r in R])),1) for m in ('home','size','planted','shift'))) for k,R in G.items()},'(n, home,size,planted,shift)')
        print('noise of the truth itself, points:',round(float(np.mean([100*np.sqrt(max(r['truth']*(100-r['truth']),1)/1e4/r['n'])*.8 for r in rows])),1))


if __name__ == "__main__":
    main()
