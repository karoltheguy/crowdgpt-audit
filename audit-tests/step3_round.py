"""Drives the project's real run_single_round_wrapper on a tiny CPU model, network stubbed."""
import os, sys, threading, types, math
os.environ["CROWDGPT_UPDATE_POLICY"]="off"; sys.path.insert(0,"/w/client")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import client as c
torch.set_num_threads(4)
for k,v in dict(VOCAB_SIZE=500,DIM=64,N_LAYERS=3,N_HEADS=4,N_KV_HEADS=2,HEAD_DIM=16,MLP_HIDDEN=96,ENG_NUM_BUCKETS=777,MAX_SEQ_LEN=64).items(): setattr(c,k,v)
cpu=torch.device("cpu"); c.train_device=cpu; c.train_backend="CPU"; SL=64
c.TimingRecorder=types.SimpleNamespace(from_env=lambda:types.SimpleNamespace(**{k:(lambda *a,**k:None) for k in("finish","set_round","phase")}))
torch.manual_seed(0); m0=c.SotaGPT("CPU",cpu)
for n,p in m0.named_parameters():
    if p.dim()>1: nn.init.normal_(p,0,.02)
def flat(m): return torch.cat([p.detach().reshape(-1) for n,p in m.named_parameters() if not n.startswith("engram.")])
W0=flat(m0).to(torch.bfloat16); E0=m0.engram.table.weight.detach().reshape(-1).to(torch.bfloat16)
c.EXPECTED_MODEL_SIZE=W0.numel(); c.EXPECTED_ENGRAM_SIZE=E0.numel()
raw=(np.fromfile("/w/hf/chunk0.bin",dtype=np.uint32)%500).astype(np.uint32)
class DS(c.StreamingShardDataset):
    def _discover(self,i): return raw.nbytes
    def _slice(self,off): return raw[off//4:(off+self.sub_size)//4].tobytes()
    def _prefetch(self,off): pass
c.StreamingShardDataset=DS
class HB:
    def __init__(s,*a,**k): s.tid=None
    def start(s):pass
    def should_stop(s): return False
    def close(s): return None
c.HeartbeatManager=HB; c.wait_for_round=lambda *a,**k:{"current_round":1}
c.recommend_batch_size=lambda *a,**k:2; c.prune_hf_cache=lambda *a,**k:None; c.prefetch_latest_hf_weights=lambda *a,**k:None
cap={}
orig=c._spk2_base_block; cap_on=[True]
def spk(model,iw,cfg,fb): cap["w"]=flat(model).clone(); cap["e"]=model.engram.table.weight.detach().clone(); cap["iw"]=iw.clone(); return orig(model,iw,cfg,fb)
c._spk2_base_block=spk
def sub(srv,h,path,size,meta,*a,**k): cap["meta"]=meta; os.unlink(path); return True
c._submit_delta_background=sub; c.SPARSE_CONTAINER="sk2"
def run(steps,accum,w=W0,tid="t1",seed=7,autocast="fp32"):
    md={"taskId":tid,"globalStep":1,"weights":{"source":"huggingface"},"datasetConfig":{"repoId":"x","chunkIdx":0,"subChunkSize":1<<20,"tokensPerSample":SL+1},
        "crossCheck":{"enabled":True,"targetSeed":seed,"targetLocalSteps":steps,"targetBatchSize":2,"targetAccumSteps":accum,"targetAutocast":autocast,"targetOptimizer":"adamw_fp32","targetDeltaCodec":"sparse","targetSparseFrac":1/32}}
    c.fetch_task_metadata=lambda *a,**k:md; c.fetch_weights_from_hf=lambda *a,**k:(w.clone(),E0.clone()); cap.clear(); logs=[]
    c.run_single_round_wrapper("http://x","t",threading.Event(),lambda k,v=None:logs.append(str(v)) if k=="log" else None)
    if "w" not in cap: print("\n".join(logs[-8:])); raise SystemExit("no delta")
    return cap["w"],cap["e"],cap["meta"],logs
def ref(steps,accum,seed=7,scale_by_actual=False):
    m=c.SotaGPT("CPU",cpu); m.load_base_weights(W0); m.engram.table.weight.data.copy_(E0.view(777,64))
    base=[p for n,p in m.named_parameters() if not n.startswith("engram.")]; mom=[(torch.zeros_like(p),torch.zeros_like(p)) for p in base]
    oe=torch.optim.SparseAdam(list(m.engram.parameters()),lr=1e-4); ds=raw[(seed%(raw.nbytes>>20))*(1<<18):][:1<<18]; n=len(ds)//(SL+1); t=0; losses=[]
    for s in range(0,steps,accum):
        mb=range(s,min(s+accum,steps)); m.zero_grad()
        for i in mb:
            idx=np.random.RandomState((seed*100003+i*1009)&0xFFFFFFFF).randint(0,n,size=2)*(SL+1)
            seq=torch.tensor(np.stack([ds[j:j+SL+1] for j in idx]).astype(np.int64))
            l=F.cross_entropy(m(seq[:,:-1],use_ckpt=False).reshape(-1,500),seq[:,1:].reshape(-1)); losses.append(l.item()); (l/(len(mb) if scale_by_actual else accum)).backward()
        g=[p.grad for p in base]; nrm=math.sqrt(sum(float(x.pow(2).sum()) for x in g)); k=min(1,1/(nrm+1e-6)); t+=1
        with torch.no_grad():
            for p,x,(a,b) in zip(base,g,mom):
                x=x*k; p.mul_(1-1e-4*.01); a.mul_(.9).add_(x,alpha=.1); b.mul_(.95).addcmul_(x,x,value=.05)
                p.sub_(1e-4*(a/(1-.9**t))/((b/(1-.95**t)).sqrt()+1e-8))
        oe.step()
    return flat(m),m.engram.table.weight.detach().clone(),losses
rel=lambda a,b,o:((a-b).norm()/(b-o).norm()).item()
if __name__=="__main__":
    Wf=W0.float(); Ef=E0.float().view(777,64)
    for steps in (40,20):
        w,e,meta,_=run(steps,8); rw,re,ls=ref(steps,8)
        print(f"1 real round, {steps} micro/8: update rel. error vs independent loop: base {rel(w,rw,Wf):.2e} engram {rel(e,re,Ef):.2e} | loss {meta['loss']:.5f} vs {np.mean(ls):.5f} tokens {meta['tokensProcessed']} params {W0.numel()}")
    w500,_,m5,_=run(500,8); a,_,_=ref(500,8); b,_,_=ref(500,8,scale_by_actual=True); cc,_,_=ref(496,8)
    print(f"2 500 micro/8: real vs ref {rel(w500,a,Wf):.2e}; last group scaled 1/8 vs 1/4 changes update by {rel(a,b,Wf):.2e}; dropping the group entirely {rel(cc,a,Wf):.2e}")
    # 3 OOM in the middle of an accumulation group
    real=c._fwl; calls=[0]
    def boom(*a,**k):
        calls[0]+=1
        if calls[0]==13: raise RuntimeError("CUDA out of memory (injected)")
        return real(*a,**k)
    c._fwl=boom; calls[0]=0
    clean,_,_,_=(lambda r:r)(ref(40,8)+(None,))
    x,_,mt,logs=run(40,8); c._fwl=real
    print("3 OOM injected at micro-step 13: difference from clean run",f"{rel(x,clean,Wf):.3f}","| logs:",[l.strip() for l in logs if any(t in l for t in("OOM","rebuilt","retry","rung","optimizer state","checkpointing"))])
    # 4 offload optimizer equivalence on CPU
    torch.cuda.synchronize=lambda *a,**k:None
    p1=[torch.randn(64,32,requires_grad=True),torch.randn(32,requires_grad=True)]; p2=[p.detach().clone().requires_grad_() for p in p1]
    o1=torch.optim.AdamW(p1,lr=1e-4,betas=(.9,.95),weight_decay=.01); o2=c._OffloadAdamW(p2,lr=1e-4)
    for s in range(100):
        for a,b in zip(p1,p2): g=torch.randn_like(a); a.grad=g.clone(); b.grad=g.clone()
        o1.step(); o2.step()
    print("4 offload AdamW vs AdamW, 100 steps, max diff",max((a-b).abs().max().item() for a,b in zip(p1,p2)))
    # 5 opt-in resume: same base vs base that moved on the server
    os.environ["CROWDGPT_UNIT_CHECKPOINT_EVERY"]="8"
    full,_,_,_=run(40,8,tid="r0")
    class Stop(Exception): pass
    def crash(tid):
        n=[0]
        def f(*a,**k):
            n[0]+=1
            if n[0]==25: raise Stop()
            return real(*a,**k)
        c._fwl=f
        try: run(40,8,tid=tid)
        except Stop: pass
        c._fwl=real
    crash("r1"); w,_,_,l=run(40,8,tid="r1"); print("5 resume, same base: rel diff from uninterrupted",f"{rel(w,full,Wf):.2e}",[q for q in l if "Resumed" in q])
    crash("r2"); torch.manual_seed(5); drift=(torch.randn_like(Wf)*(full-Wf).norm()/Wf.numel()**.5); W1=(Wf+drift).to(torch.bfloat16)
    w,_,_,l=run(40,8,tid="r2",w=W1); d=w-W1.float(); dr=W1.float()-Wf
    print("  resume after server moved by 'drift' (same norm as a round): cos(delta, -drift) =",f"{F.cosine_similarity(d,-dr,0).item():.3f}","cos(delta, honest update) =",f"{F.cosine_similarity(d,full-Wf,0).item():.3f}",[q for q in l if "Resumed" in q])
    w,_,_,l=run(40,8,tid="r3",w=W1); d=w-W1.float(); print("  control, no resume, moved base: cos(delta,-drift) =",f"{F.cosine_similarity(d,-dr,0).item():.3f}")
