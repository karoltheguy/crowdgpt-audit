import json,re,random,collections,numpy as np
from tokenizers import Tokenizer
import glob
s=json.load(open("/w/hf4/s/sizes.json")); ch=[(v[1],v[0]//(10<<20)) for v in s.values()]; rng=random.Random(1)
print("1 expected distinct windows in a pool's slice of 1279, drawn with replacement at bs=2")
for vr,st in ((6,375),(8,500),(12,750),(16,1000),(24,1500),(40,2500)):
    d=2*st; u=1279*(1-(1-1/1279)**d); print(f"  {vr} GB: {st} steps, {d} draws, {u:.0f} distinct = {u/1279:.0%} of the slice, {1-u/d:.0%} of draws are repeats")
print("2 repeated slices over the run (one random slice per pool, shuffled chunks)")
for N in (2000,5649,20000,56490):
    out=[]
    for uniq in (False,True):
        seen=set(); rep=0; k=0; order=[]
        while k<N:
            if not order: order=list(range(len(ch))); rng.shuffle(order)
            i=order.pop(); h,n=ch[i]; key=((i if uniq else h),rng.randrange(n)); rep+=key in seen; seen.add(key); k+=1
        out.append(rep/N)
    print(f"  after {N} pools: {out[0]:.1%} of slices already used (with duplicate files) vs {out[1]:.1%} if all files were different")
tk=Tokenizer.from_file("/w/hf4/tok/tokenizer.json"); ok=n=tot=0
for f in sorted(glob.glob("/w/hf4/s/chunk_*")):
    a=np.fromfile(f,dtype=np.uint32); e=np.flatnonzero(a==151645)
    for i in range(min(20,len(e)-1)):
        d=a[e[i]+1:e[i+1]].tolist()
        if 8<=len(d)<=3000: r=tk.encode(tk.decode(d,skip_special_tokens=False),add_special_tokens=False).ids; n+=1; ok+=r==d
print(f"3 documents that re-tokenize to exactly the same ids: {ok}/{n}")
