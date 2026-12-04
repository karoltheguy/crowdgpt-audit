"""References for step8_pipeline.py: token-frequency baseline, and one client training alone, 18 real rounds in a row (the pipeline's 60 pools x weight 0.1 x lr 3)."""
import sys; sys.path[:0]=["/w/t"]
import numpy as np,torch,torch.nn.functional as F,step3_round as r; c=r.c
full=r.raw; hold=full[2_100_000:]; r.raw=full[:2_097_152]; ev=torch.tensor(hold[:400*65].astype(np.int64)).view(400,65); m=c.SotaGPT("CPU",r.cpu)
p=np.bincount(r.raw,minlength=500)+1.; p/=p.sum(); print(f"token-frequency baseline: {-np.log(p[ev[:,1:].numpy()]).mean():.4f}",flush=True)
def held(w,e):
    m.load_base_weights(w); m.engram.table.weight.data.copy_(e.view(777,64)); m.eval()
    with torch.no_grad(): return F.cross_entropy(m(ev[:,:-1],use_ckpt=False).reshape(-1,500),ev[:,1:].reshape(-1)).item()
w,e=r.W0,r.E0; rng=np.random.RandomState(0)
for k in range(18):
    r.E0=e; a,b,_,_=r.run(500,8,w=w,tid=f"s{k}",seed=int(rng.randint(1<<30))); w=a.to(torch.bfloat16); e=b.reshape(-1).to(torch.bfloat16)
    if k%3==2: print(f"one client alone, {k+1} rounds: held-out {held(w.float(),e.float()):.4f}",flush=True)
