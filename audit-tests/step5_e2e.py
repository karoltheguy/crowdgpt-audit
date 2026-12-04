"""Real client round (tiny model) -> real upload file -> real server handler -> real aggregation."""
import sys,os,shutil; sys.path[:0]=["/w/t","/w/pydeps","/w/pydeps2"]
import numpy as np, torch
import step3_round as r; c=r.c
import crowd_sparse as cs
sys.path.insert(0,"/w/server"); import server as s, logging; logging.disable(logging.INFO)
N=r.W0.numel(); D=64; B=777
s.MODEL_SIZE=N; s.ENG_NUM_BUCKETS=B; s.MODEL_CONFIG["dim"]=D; s.ORCH=None; s.get_current_user=lambda q:None
for k in("handle_checkpoints","load_model_weights","load_engram_weights","save_global_state"): setattr(s,k,lambda *a,**k:True)
s.FL_CONFIG.update(WEIGHT_DECAY=0.0,MIN_LR_MULT=1.0); s.HARDEN.update(LOSS_CHECK_MODE="on",REQUIRE_TASK_TICKET=False,MIN_TRAIN_TIME_S=0,MIN_SUBMIT_INTERVAL_S=0,MIN_FREE_DISK_UPLOAD_BYTES=0)
s.round_state.update(current_round=1,is_aggregating=False); K="ck-test"
class Q: 
    client=type("C",(),{"host":"127.0.0.1"})(); headers={"X-Client-Id":K,"X-Client-Delta-Codec":"sparse"}; url=type("U",(),{"path":"/fl/submit"})()
files=[]
def keep(srv,h,path,size,meta,*a,**k): q=f"/tmp/u{len(files)}.gz"; shutil.move(path,q); files.append((q,meta)); r.cap["meta"]=meta; return True
c._submit_delta_background=keep
def submit(i):
    q,meta=files[i]; tid=meta["taskId"]; s.db["tasks"][tid]={"poolId":"p1","shardId":"p1","chunkIdx":0,"round":1,"targetLocalSteps":40,"targetBatchSize":2,"targetSeed":7,"targetAutocast":"fp32","targetOptimizer":"adamw_fp32"}
    s.pools.clear(); s.pools["p1"]={"pool_id":"p1","clients":[K,"other"],"status":"training","deltas":{},"chunk_idx":0,"round":1,"target_steps":40}; s.client_hardware[K]={"autocast":"fp32","optim":"adamw32"}
    s.submit_counts_client.clear(); s.submit_counts_subnet.clear(); s.client_last_submit.clear()
    p=q+".c"; shutil.copy(q,p); resp=s.process_compressed_payload(p,"127.0.0.1",K,Q(),None); d=s.pools["p1"]["deltas"].get(K)
    if d is None: raise SystemExit(("rejected",resp))
    return d
def agg(path,tokens): 
    s._ROUND_WEIGHT["applied"]=0.0; s._ROUND_TOKENS["est"]=float(tokens); s.apply_round_aggregation([{"pool_id":"p1","chunk_idx":0,"deltas":[(path,1.0)],"tokens":tokens,"target_steps":40}])
Wf=r.W0.float(); Ef=r.E0.float().view(B,D)
def indep(d):   # independent decode target: top-128 of every 4096 block, values = mean of each 3-sigma bin
    out=torch.zeros(N)
    for a in range(0,N,4096):
        x=d[a:a+4096]; m=max(1,round(len(x)/32)); i=x.abs().topk(m).indices; v=x[i]; mu,sd=v.mean(),v.std(unbiased=False); q=v.clone()
        b=torch.bucketize(v,torch.stack([mu-3*sd,mu,mu+3*sd]),right=True)
        for j in range(4):
            if (b==j).any(): q[b==j]=v[b==j].mean()
        out[a+i]=q
    return out
# round 1 and 2 of the same client, so error feedback is in play
w1,e1,m1,_=r.run(40,8,tid="a"); res1=c._SPARSE["residual"].astype(np.float32).copy()
w2,e2,m2,_=r.run(40,8,tid="b",seed=8); res2=c._SPARSE["residual"].astype(np.float32).copy()
d1,d2=w1-Wf,w2-Wf; i1=indep(d1); i2=indep(d2+torch.from_numpy(res1))
s.CROWDGPT_OUTER_MOMENTUM=0.0; s.FL_CONFIG["SERVER_LR"]=1.0
s.global_weights=Wf.clone(); s.global_engram_weights=Ef.reshape(-1).clone(); s.global_step=0
tk=m1["tokensProcessed"]; p1=submit(0); agg(p1,tk); a1=s.global_weights-Wf; g1=s.global_engram_weights.view(B,D)-Ef
rel=lambda a,b:((a-b).norm()/b.norm()).item()
print(f"1 server-applied base update vs independent top-k/2-bit: rel. error {rel(a1,i1):.2e}; nonzero {int((a1!=0).sum())} of {N} = {(a1!=0).float().mean():.2%}")
print(f"2 nothing lost: sent + residual vs delta, round 1 {rel(a1+torch.from_numpy(res1),d1):.2e}")
de=e1-Ef; ix=torch.where(g1.abs().sum(1)>0)[0]; print(f"3 engram: {len(ix)} of {B} rows applied, rel. error on them {rel(g1[ix],de[ix]):.2e}, share of update mass sent {(de[ix].abs().sum()/de.abs().sum()).item():.1%}; they are the largest rows {set(ix.tolist())==set(de.abs().sum(1).topk(len(ix)).indices.tolist())}")
x=s.global_weights.clone(); p2=submit(1); agg(p2,tk); a2=s.global_weights-x
print(f"4 second round with error feedback: vs independent {rel(a2,i2):.2e}; delta + old residual = sent + new residual {rel(a2+torch.from_numpy(res2),d2+torch.from_numpy(res1)):.2e}")
for nm,d in(("round 1",d1),("round 2 + feedback",d2+torch.from_numpy(res1))): q=indep(d); print(f"  {nm}: share of |delta| sent {(q.abs().sum()/d.abs().sum()).item():.1%}, energy of selected {(d[q!=0].pow(2).sum()/d.pow(2).sum()).item():.1%}, cos(sent,true) {torch.cosine_similarity(q,d,0).item():.3f}, 2-bit error of selected values {((q-d)[q!=0].norm()/d[q!=0].norm()).item():.1%}")
# default outer settings
s.CROWDGPT_OUTER_MOMENTUM=0.9; s.FL_CONFIG["SERVER_LR"]=3.0; s.global_weights=Wf.clone(); s._OUTER.pop("grad",None)
try: os.remove(s.OUTER_MOMENTUM_FILE)
except OSError: pass
agg(submit(0),tk); u1=s.global_weights-Wf; y=s.global_weights.clone(); agg(submit(1),tk); u2=s.global_weights-y
print(f"5 default outer step (lr 3, momentum 0.9): update 1 = {torch.dot(u1,a1).item()/a1.norm().item()**2:.2f} x delta 1; update 2 vs 5.7*d2 - 2.7*d1: rel. error {rel(u2,5.7*a2-2.7*a1):.2e}")
print("6 sizes: upload",os.path.getsize(files[0][0]),"bytes; dense bf16 base would be",2*N)
