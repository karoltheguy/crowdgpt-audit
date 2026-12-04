"""Many clients, real code end to end: client round -> upload file -> upload handler -> cross-check -> online merge -> next client.
Shipped defaults: lr 1e-4, 500 micro-steps / 8, SPK2 1/32 with error feedback, duos, server lr 3, momentum 0.9, one update per pool."""
import time,threading; _real=time.sleep; _main=threading.main_thread()
def _sleep(x):  # park the server's background loops, which would otherwise drop a pool whose clients send no heartbeat
    if threading.current_thread() is not _main: threading.Event().wait()
    return _real(min(x,.01))
time.sleep=_sleep
import sys; sys.path[:0]=["/w/t"]; src=open("/w/t/step5_e2e.py").read(); exec(src[:src.index("Wf=r.W0.float()")])
import time,torch.nn.functional as F
LAG=2; PER=10; ROUNDS=int(sys.argv[1]); SLOTS=6; rng=np.random.RandomState(0)
full=r.raw; hold=full[2_100_000:]; r.raw=full[:2<<20>>1<<1][:2_097_152]       # train on the first 8 MiB, hold out the rest
ev=torch.tensor(hold[:400*65].astype(np.int64)).view(400,65)
m=c.SotaGPT("CPU",r.cpu)
def held(w,e):
    m.load_base_weights(w); m.engram.table.weight.data.copy_(e.view(B,D)); m.eval()
    with torch.no_grad(): return F.cross_entropy(m(ev[:,:-1],use_ckpt=False).reshape(-1,500),ev[:,1:].reshape(-1)).item()
s._spawn_pool_completion=s._complete_pool_sync; s._persist_pool_status=s._persist_pool_removed=lambda *a,**k:None; s._pub_pool_result=lambda *a,**k:None; s._wait_no_serving=lambda *a,**k:None
s.global_weights=r.W0.float().clone(); s.global_engram_weights=r.E0.float().clone(); s.global_step=0; s.FL_CONFIG["SERVER_LR"]=3.0; s.CROWDGPT_OUTER_MOMENTUM=0.9
print("merge mode",s.CROWDGPT_AGG_MODE,"| server lr",s.FL_CONFIG["SERVER_LR"],"momentum",s.CROWDGPT_OUTER_MOMENTUM,"| client lr",getattr(c,"LEARNING_RATE","see step 3"))
try: os.remove(s.OUTER_MOMENTUM_FILE)
except OSError: pass
s._ROUND_TOKENS.update(est=float(PER*2*500*2*64),seen=0); s._ROUND_WEIGHT["applied"]=0.0
hist=[(s.global_weights.clone(),s.global_engram_weights.clone())]; res={}; t0=time.time()
print(f"start: held-out {held(*hist[0]):.4f}",flush=True)
for k in range(ROUNDS*PER):
    w,e=hist[max(0,len(hist)-1-LAG)]; r.E0=e.to(torch.bfloat16); files.clear(); pid=f"p{k}"; seed=int(rng.randint(1<<30)); names=[f"ck-{2*(k%SLOTS)+j}" for j in(0,1)]
    st=s.global_step
    for j,nm in enumerate(names):
        c._SPARSE["residual"]=res.get(nm); r.run(500,8,w=w.to(torch.bfloat16),tid=f"{pid}-{j}",seed=seed); res[nm]=c._SPARSE["residual"]
        if j==0: s.pools.clear(); s.pools[pid]={"pool_id":pid,"clients":names,"status":"training","deltas":{},"chunk_idx":0,"round":1,"target_steps":500}
        q,meta=files[-1]; tid=meta["taskId"]; s.db["tasks"][tid]={"poolId":pid,"shardId":pid,"chunkIdx":0,"round":1,"targetLocalSteps":500,"targetBatchSize":2,"targetSeed":seed,"targetAutocast":"fp32","targetOptimizer":"adamw_fp32"}
        s.client_hardware[nm]={"autocast":"fp32","optim":"adamw32"}; Q.headers={"X-Client-Id":nm,"X-Client-Delta-Codec":"sparse"}
        s.submit_counts_client.clear(); s.submit_counts_subnet.clear(); s.client_last_submit.clear(); resp=s.process_compressed_payload(q,"127.0.0.1",nm,Q(),None)
    if s.global_step!=st+1: raise SystemExit(("pool not applied",k,resp))
    hist=(hist+[(s.global_weights.clone(),s.global_engram_weights.clone())])[-(LAG+2):]
    if (k+1)%PER==0:
        print(f"round {(k+1)//PER}: step {s.global_step}, held-out {held(*hist[-1]):.4f}, weight used {s._ROUND_WEIGHT['applied']:.2f}, {time.time()-t0:.0f}s",flush=True)
        s._ROUND_TOKENS["est"]=float(s._ROUND_TOKENS["seen"] or s._ROUND_TOKENS["est"]); s._ROUND_TOKENS["seen"]=0; s._ROUND_WEIGHT["applied"]=0.0
