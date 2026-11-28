"""Additional unequal-class exhaustive checks."""
import itertools
import numpy as np
from shared_shift import ba_bounds
rng=np.random.default_rng(131)
for _ in range(500):
    n=int(rng.integers(3,8)); p=int(rng.integers(1,n)); y=np.arange(n)<p; a,b=sorted(rng.integers(-5,6,2)); sets=[sorted(set(rng.integers(-4,5,3))) for i in y]; z=[(min(s),max(s)) for s in sets];t=sorted({a,b,*[v for s in sets for v in s if a<=v<=b]}); vals=[]
    for s in itertools.product(*sets):
        for h in t:
            pred=np.array(s)>h; vals.append((sum(pred&y)/p+sum(~pred&~y)/(n-p))/2)
    exact,outer=ba_bounds(y,z,(a,b)); assert np.allclose(exact,[min(vals),max(vals)]) and outer[0]<=exact[0]<=exact[1]<=outer[1]
print('500 additional variable-class exhaustive checks passed')
