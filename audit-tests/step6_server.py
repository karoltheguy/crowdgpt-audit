"""Real server aggregation code on a small vector: momentum formula, safety weights, engram, norm limits."""
import sys,os; sys.path[:0]=["/w/t","/w/pydeps","/w/pydeps2","/w/client","/w/server"]
import json,struct,numpy as np,torch,logging
import server as s; logging.disable(logging.CRITICAL)
N=40960; D=64; B=50; s.MODEL_SIZE=N; s.ENG_NUM_BUCKETS=B; s.MODEL_CONFIG["dim"]=D; s.ORCH=None
for k in("handle_checkpoints","load_model_weights","load_engram_weights","save_global_state"): setattr(s,k,lambda *a,**k:True)
s.HARDEN["MIN_FREE_DISK_UPLOAD_BYTES"]=0; s.FL_CONFIG["MIN_LR_MULT"]=1.0; LR=s.FL_CONFIG["SERVER_LR"]; MOM=s.CROWDGPT_OUTER_MOMENTUM; print("shipped lr",LR,"momentum",MOM,"fallback",s.CROWDGPT_GATE_FALLBACK)
g=torch.Generator().manual_seed(0); W0=torch.randn(N,generator=g)*.02; E0=torch.randn(B*D,generator=g)*.02; cnt=[0]
def mk(scale=1e-3,frac=1/32,row=3,rs=.01):
    k=int(N*frac); i=torch.randperm(N,generator=g)[:k].sort().values; v=(torch.randn(k,generator=g)*scale).to(torch.bfloat16).float()
    ev=(torch.randn(1,D,generator=g)*rs).to(torch.bfloat16); blk=s._encode_sparse_block(i,v,N)
    md=json.dumps({"delta_norm":float(v.norm()),"tokensProcessed":1000,"baseCodec":"sparse","baseBytes":len(blk),"baseCount":k}).encode()
    p=f"/tmp/d{cnt[0]}.bin"; cnt[0]+=1
    with open(p,"wb") as f:
        f.write(struct.pack("<I",len(md))+md+blk+struct.pack("<I",1)+np.array([row],dtype=np.uint32).tobytes()+ev.view(torch.uint16).numpy().tobytes())
    d=torch.zeros(N); d[i]=v; return p,d,ev.float().reshape(-1)
def reset(m=MOM,est=10000.,applied=0.):
    s.global_weights=W0.clone(); s.global_engram_weights=E0.clone(); s.global_step=0; s.CROWDGPT_OUTER_MOMENTUM=m; s._OUTER["grad"]=None
    try: os.remove(s.OUTER_MOMENTUM_FILE)
    except OSError: pass
    s._ROUND_TOKENS["est"]=est; s._ROUND_WEIGHT["applied"]=applied
ap=lambda deltas,tok: s.apply_round_aggregation([{"pool_id":"p","chunk_idx":0,"deltas":deltas,"tokens":tok}])
rel=lambda a,b:((a-b).norm()/b.norm()).item()
reset(); print("0 momentum buffer available:",s._outer_grad_buffer() is not None,"free disk GB",round(s._free_disk_bytes()/1e9,1))
# 1 momentum: ten identical-size pools, pool weight 0.1 each
reset(); ds=[]; worst=0
for t in range(10):
    p,d,_=mk(); ds.append(d); ap([(p,1.0)],1000)
    x=s.global_weights-W0; plain=LR*.1*sum(ds); worst=max(worst,rel(x,plain+LR*MOM*.1*d))
print(f"1 after each of 10 updates, weights = plain SGD (no momentum) + {LR*MOM:.1f} x last update; worst rel. error {worst:.1e}")
v=torch.zeros(N); y=torch.zeros(N)
for d in ds: v=MOM*v+.1*d; y+=LR*(.1*d+MOM*v)
same=[ds[0]]*30; 
reset(); p0=None
for t in range(30):
    p,d,_=mk(); 
    if t==0: d0=d; raw=open(p,"rb").read()
    open(p,"wb").write(raw); ap([(p,1.0)],300)
tot=torch.dot(s.global_weights-W0,d0)/d0.norm()**2; v=0;z=0
for t in range(30): v=MOM*v+.03; z+=LR*(.03+MOM*v)
print(f"2 thirty identical updates of weight 0.03: server moves {tot:.2f} x delta; plain SGD {LR*.9:.2f}; textbook Nesterov (PyTorch, DiLoCo paper) {z:.2f}")
# 3 unverified 0.5 weight, base and engram
for nm,w in (("verified weight 1.0",1.0),("unverified weight 0.5",s.UNVERIFIED_POOL_WEIGHT)):
    reset(0.0); p,d,e=mk(); ap([(p,w)],1000); b=torch.dot(s.global_weights-W0,d)/d.norm()**2; q=(s.global_engram_weights-E0)[3*D:4*D]; print(f"3 {nm}: base moved {b:.3f} x delta, engram row moved {(torch.dot(q,e)/e.norm()**2):.3f} x delta")
# 4 budget exhausted
reset(0.0,applied=.95); p,d,_=mk(); ap([(p,1.0)],1000); a=torch.dot(s.global_weights-W0,d)/d.norm()**2; p,d,_=mk(); x=s.global_weights.clone(); st=s.global_step; ap([(p,1.0)],1000)
print(f"4 pool asking 0.10 with 0.05 budget left: moved {a:.3f}; next pool: moved {(s.global_weights-x).norm():.3f}, step advanced {s.global_step-st}")
# 5 the cross-check as shipped: honest, random, and reversed deltas in one pool
P=[mk()[0],mk(scale=1.)[0]]; k,w,f,dis=s._cross_check_cohort(P,N); print(f"5 shipped gate: honest + random delta 1000x larger -> kept {len(k)} of 2, flagged {len(f)}, weights {w}")
P=[mk()[0],mk(scale=1.)[0]]; k,w,f,dis=s._legacy_cross_check_cohort(P,N); print(f"5 legacy gate same pair -> kept {len(k)}, flagged {len(f)}, discarded both {len(dis)==2}")
print("6 norm limit at 500 / 1500 micro-steps:",[round(s.compute_max_allowed_norm(x),0) for x in(500,1500)],"; largest possible-ish AdamW move, lr 1e-4:",[round(st*1e-4*657787392**.5) for st in(63,188)])
