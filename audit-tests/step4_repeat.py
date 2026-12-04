"""Toy: reset AdamW every 63 steps (the project's choice) vs keep it vs warm up. Single worker, real text tokens."""
import sys,os; os.environ["CROWDGPT_UPDATE_POLICY"]="off"; sys.path.insert(0,"/w/client")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, client as c
torch.set_num_threads(4); V=1000
for k,v in dict(VOCAB_SIZE=V,DIM=64,N_LAYERS=3,N_HEADS=4,N_KV_HEADS=2,HEAD_DIM=16,MLP_HIDDEN=128,ENG_NUM_BUCKETS=3000,MAX_SEQ_LEN=64).items(): setattr(c,k,v)
cpu=torch.device("cpu"); T=64; BS=8; H=63; ROUNDS=20
a=[np.fromfile(f"/w/hf/chunk{i}.bin",dtype=np.uint32) for i in(0,1500,4000)]
ids,n=np.unique(np.concatenate(a),return_counts=True); top=ids[np.argsort(-n)[:V-1]]; mp=np.full(int(ids.max())+1,V-1); mp[top]=np.arange(V-1)
a=[mp[x] for x in a]; tr=np.concatenate([x[:-200000] for x in a]); va=np.concatenate([x[-200000:] for x in a])
def bat(d,rng,bs): s=rng.randint(0,len(d)-T-1,bs); b=torch.tensor(np.stack([d[i:i+T+1] for i in s])); return b[:,:-1],b[:,1:]
ev=[bat(va,np.random.RandomState(999+i),64) for i in range(8)]
def loss(m,x,y): return F.cross_entropy(m(x,use_ckpt=False).reshape(-1,V),y.reshape(-1))
def go(draws_per_window,lr,seed):
    torch.manual_seed(seed); m=c.SotaGPT("CPU",cpu)
    for n,p in m.named_parameters():
        if p.dim()>1: nn.init.normal_(p,0,.02/(6**.5 if n.endswith(("wo.weight","w3.weight")) else 1))
    rng=np.random.RandomState(seed); out=[]; D=H*BS; tl=[]
    for r in range(ROUNDS):
        ob,oe=c._build_optimizers(m,lr=lr); avail=D if not draws_per_window else round(D/draws_per_window)
        base=rng.randint(0,len(tr)-(D+1)*(T+1)); w=np.arange(avail)*(T+1)+base
        pick=rng.permutation(D) if not draws_per_window else rng.randint(0,avail,D); ls=[]
        for s in range(H):
            b=torch.tensor(np.stack([tr[w[k]:w[k]+T+1] for k in pick[s*BS:(s+1)*BS]])); l=loss(m,b[:,:-1],b[:,1:]); l.backward(); ls.append(l.item()); c._clip_base_grads(m); ob.step(); oe.step(); ob.zero_grad(); oe.zero_grad()
        tl.append(np.mean(ls))
    with torch.no_grad(): return np.mean([loss(m,x,y).item() for x,y in ev]),np.mean(tl[-5:])
for lr in (1e-3,):
    for q in (0,.78,2.35,3.9):
        r=np.array([go(q,lr,s) for s in (1,2,3)]); print(f"lr {lr:g} draws per window {q or 'each window once'}: held-out {r[:,0].mean():.4f} (sd {r[:,0].std():.4f}), reported training loss last 5 rounds {r[:,1].mean():.4f}",flush=True)
