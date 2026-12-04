"""Client 4.11: real round against an independent loop that uses the new reading order, plus the share of repeated windows."""
import sys; sys.path.insert(0,"/w/t")
import numpy as np, torch, torch.nn.functional as F, math, logging
import step3_round as r; c=r.c; logging.disable(logging.WARNING); SL=64
def ref(steps,accum,seed=7):
    m=c.SotaGPT("CPU",r.cpu); m.load_base_weights(r.W0); m.engram.table.weight.data.copy_(r.E0.view(777,64))
    base=[p for n,p in m.named_parameters() if not n.startswith("engram.")]; mom=[(torch.zeros_like(p),torch.zeros_like(p)) for p in base]
    oe=torch.optim.SparseAdam(list(m.engram.parameters()),lr=1e-4); ds=r.raw[(seed%(r.raw.nbytes>>20))*(1<<18):][:1<<18]; n=len(ds)//(SL+1); t=0; losses=[]
    order=np.concatenate([np.random.RandomState([seed,e]).permutation(n) for e in range(steps*2//n+1)])
    for s in range(0,steps,accum):
        m.zero_grad()
        for i in range(s,min(s+accum,steps)):
            seq=torch.tensor(np.stack([ds[j*(SL+1):(j+1)*(SL+1)] for j in order[2*i:2*i+2]]).astype(np.int64))
            l=F.cross_entropy(m(seq[:,:-1],use_ckpt=False).reshape(-1,500),seq[:,1:].reshape(-1)); losses.append(l.item()); (l/accum).backward()
        g=[p.grad for p in base]; k=min(1,1/(math.sqrt(sum(float(x.pow(2).sum()) for x in g))+1e-6)); t+=1
        with torch.no_grad():
            for p,x,(a,b) in zip(base,g,mom):
                x=x*k; p.mul_(1-1e-4*.01); a.mul_(.9).add_(x,alpha=.1); b.mul_(.95).addcmul_(x,x,value=.05)
                p.sub_(1e-4*(a/(1-.9**t))/((b/(1-.95**t)).sqrt()+1e-8))
        oe.step()
    return r.flat(m),m.engram.table.weight.detach().clone(),losses
Wf=r.W0.float(); Ef=r.E0.float().view(777,64)
for steps in (40,500):
    w,e,meta,_=r.run(steps,8); rw,re,ls=ref(steps,8)
    print(f"client {c.CLIENT_VERSION}: real round {steps} micro/8 vs independent loop: base {r.rel(w,rw,Wf):.1e} engram {r.rel(e,re,Ef):.1e} loss {meta['loss']:.5f} vs {np.mean(ls):.5f}")
class D(c.StreamingShardDataset.__mro__[1]):   # the client's own sampler at real sizes, with stubbed bytes
    def _discover(s,i): return 400_000_000
    def _slice(s,off): return np.zeros(s.sub_size//4,dtype=np.uint32).tobytes()
for card,steps in (("8 GB",500),("16 GB",1000),("24 GB",1500),("40 GB+",2500)):
    d=D("x",0,10<<20,2049,12345,None,cohort_mode=True,steps=steps,bs=2); w=np.concatenate([d._cohort_windows(2*i,2) for i in range(steps)])
    print(f"{card}: {2*steps} windows drawn, {1-len(set(w.tolist()))/len(w):.0%} repeats, slice {d.sub_size>>20} MiB")
