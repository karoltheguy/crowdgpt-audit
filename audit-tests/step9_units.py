"""Isolated checks of the opt-in methods, project code on a tiny model."""
import sys,os; sys.path[:0]=["/w/t"]
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import step3_round as r; c=r.c; SL=64; V=500
def fresh(seed=1):
    torch.manual_seed(seed); m=c.SotaGPT("CPU",r.cpu); m.load_base_weights(r.W0); m.engram.table.weight.data.copy_(r.E0.view(777,64)); return m
def batch(n,off=0): a=torch.tensor(r.raw[off:off+n*(SL+1)].astype(np.int64)).view(n,SL+1); return a[:,:-1],a[:,1:]
class Lad: loss_chunk=256
g=lambda m:torch.cat([(p.grad.to_dense() if p.grad.is_sparse else p.grad).reshape(-1) for n,p in m.named_parameters() if n.startswith("blocks.")])
# 1 MTP weight under gradient accumulation
import crowd_mtp as mt
for A in (1,8):
    c._MTP.update(loaded=True,cfg=mt.MTPConfig(tokens=4,weight=.2)); m=fresh(); mt.attach(m,c._MTP["cfg"]); m.zero_grad(); rep=[]
    for i in range(A): x,y=batch(2,i*500); lo,_=c._train_step(m,x,y,SL,False,torch.float32,1/A,False,Lad(),None); rep.append(lo.item()*A)
    G=g(m); R=[]
    for w in ("ce","mtp"):
        q=fresh(); mt.attach(q,c._MTP["cfg"]); q.zero_grad()
        for i in range(A):
            x,y=batch(2,i*500); l=(F.cross_entropy(q(x,use_ckpt=False).reshape(-1,V),y.reshape(-1)) if w=="ce" else mt.mtp_loss(q,x,y,mt.MTPConfig(tokens=4,weight=1.0)))/A; l.backward()
            if w=="ce": ce=(ce if i else 0)+l.item()
        R.append(g(q))
    k=torch.linalg.lstsq(torch.stack(R,1),G[:,None]).solution.flatten().tolist()
    print(f"1 MTP, weight set to 0.2, accumulation {A}: gradient = {k[0]:.3f} x next-token + {k[1]:.3f} x MTP | reported loss {np.mean(rep):.3f}, true next-token loss {ce:.3f}",flush=True)
c._MTP.update(loaded=True,cfg=None)
# 2 ReLoRA merge
import crowd_relora as rl
m=fresh(); n=rl.attach(m,rank=8); P=rl.trainable_parameters(m); o=torch.optim.AdamW(P,lr=3e-3); x,y=batch(8)
def go(k):
    for s in range(k): l=F.cross_entropy(m(x,use_ckpt=False).reshape(-1,V),y.reshape(-1)); o.zero_grad(); l.backward(); o.step()
    return l.item(),sum(p.grad.abs().sum().item() for p in P),sum(p.detach().abs().sum().item() for p in P)
a=go(20); rl.merge(m); b=go(20); print(f"2 ReLoRA ({n} layers): 20 steps loss {a[0]:.3f}, adapter gradient {a[1]:.2e}; after merge(), 20 more steps: loss {b[0]:.3f}, adapter gradient {b[1]:.1e}, adapter weights {b[2]:.1e}")
for q in m.modules():
    if isinstance(q,rl.LoRALinear): nn.init.kaiming_uniform_(q.A,a=5**.5)
b=go(20); print(f"  after re-initialising A as in the paper: loss {b[0]:.3f}, adapter gradient {b[1]:.2e}",flush=True)
# 3 DUST noise
import crowd_dust as du, crowd_paradigm as cp
seen=[]; od=du._draw
def spy(layers,rows,seq,*,cfg,step,draw):
    z=od(layers,rows,seq,cfg=cfg,step=step,draw=draw); seen.append((step,draw,float(next(iter(z.values())).sum()))); return z
du._draw=spy; m=fresh(); p=cp.select("dust",dust_population=4); p.attach(m); m.paradigm_obj=p
for i in range(3): x,y=batch(2,i*500); c._train_step(m,x,y,SL,False,torch.float32,1/8,False,Lad(),None)
du._draw=od; print("3 DUST through the client step, noise checksum for draws 0-3 in three successive steps:",[[round(z[2],3) for z in seen[i*4:i*4+4]] for i in range(3)],"step argument",{z[0] for z in seen})
# 4 DiLoCo coordinator
import crowd_diloco as dl
N=20000; rng=np.random.RandomState(0); th=rng.randn(N).astype(np.float32)*.02; d=rng.randn(N).astype(np.float32)*1e-3
for nm,what,bud in (("whole weights, budget covers everything",th+d,N*6),("whole weights, budget 10%",th+d,N*6//10),("deltas, as the docstring says",d,N*6)):
    k=dl.DilocoCoordinator(dl.DilocoConfig(budget_bytes=bud),N); [k.submit(q,0,what) for q in "ab"]; new,_=k.finalize(th); mv=new-th
    print(f"4 DiLoCo, peers send {nm}: step = {np.dot(mv,d)/np.dot(d,d):+.2f} x true delta, |step|/|delta| {np.linalg.norm(mv)/np.linalg.norm(d):.1f}, |weights| {np.linalg.norm(th):.2f} -> {np.linalg.norm(new):.2f}")
print("  budget share of the real model: {:.1%} of {:,} parameters".format(dl.DEFAULT_BUDGET_BYTES/6/657787392,657787392))
try: k.submit("late",0,d); print("  one round late: accepted")
except Exception as e: print("  one round late:",type(e).__name__,e,"| counted as dropped:",k.dropped_stale)
