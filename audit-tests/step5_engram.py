import numpy as np
B=227865; CAP=int(B*.10); T=2049
def buckets(tok):
    px=np.concatenate([[0],tok[:-1]]).astype(np.int64); return (px*1000003+tok)%B
sets=[]
print(f"cap = {CAP} rows of {B}")
for f in (0,1500,4000):
    d=np.fromfile(f"/w/hf/chunk{f}.bin",dtype=np.uint32).astype(np.int64); n=len(d)//T
    for steps in (500,1500):
        rng=np.random.RandomState(1); ng=steps//8; cnt=np.zeros(B,np.int32); occ=np.zeros(B,np.int64)
        for g in range(ng):
            s=set()
            for k in range(16):
                w=d[rng.randint(0,n)*T:][:T-1]; b=buckets(w); s.update(np.unique(b).tolist()); np.add.at(occ,b,1)
            cnt[list(s)]+=1
        touched=(cnt>0).sum(); order=np.argsort(-cnt); top=order[:CAP]
        print(f"chunk {f}, {steps} micro-steps: rows touched {touched} ({touched/B:.0%}); top 10% by steps touched cover {cnt[top].sum()/cnt.sum():.0%} of row-updates, {occ[top].sum()/occ.sum():.0%} of token lookups")
        if steps==500: sets.append(set(top.tolist()))
print("rows sent by all three example pools",len(sets[0]&sets[1]&sets[2]),"by at least one",len(set.union(*sets)),f"= {len(set.union(*sets))/B:.0%} of table")
