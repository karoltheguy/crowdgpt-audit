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
def go(mode,lr,seed):
    torch.manual_seed(seed); m=c.SotaGPT("CPU",cpu)
    for n,p in m.named_parameters():
        if p.dim()>1: nn.init.normal_(p,0,.02/(6**.5 if n.endswith(("wo.weight","w3.weight")) else 1))
    rng=np.random.RandomState(seed); out=[]; ob=None
    for r in range(ROUNDS):
        if ob is None or mode!="keep": ob,oe=c._build_optimizers(m,lr=lr)
        for s in range(H):
            if mode=="warm":
                for o in ob.opts+[oe]:
                    for g in o.param_groups: g["lr"]=lr*min(1,(s+1)/10)
            x,y=bat(tr,rng,BS); loss(m,x,y).backward(); c._clip_base_grads(m); ob.step(); oe.step(); ob.zero_grad(); oe.zero_grad()
        if r in(4,9,19):
            with torch.no_grad(): out.append(np.mean([loss(m,x,y).item() for x,y in ev]))
    return out
import time; t0=time.time(); go("keep",1e-3,1); print("one run takes",round(time.time()-t0),"s",flush=True)
for lr in (1e-4,1e-3):
    for mode in ("keep","reset","warm"):
        q=np.array([go(mode,lr,s) for s in (1,2,3)]); print(f"lr {lr:g} {mode:5s} held-out loss after 5/10/20 rounds: {np.round(q.mean(0),4)}  sd {np.round(q.std(0),4)}",flush=True)
