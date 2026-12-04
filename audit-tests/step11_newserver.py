"""Newest public server file (de4bb5b): what it does with a pool of two honest, readable deltas, and its default settings."""
import sys; sys.path[:0]=["/w/pydeps","/w/pydeps2","/w/server"]
import json,struct,logging,torch,server as s; logging.disable(50)
N=40960; s.MODEL_SIZE=N; s.ORCH=None; s._mem_guard=lambda *a,**k:True
def mk(i):
    g=torch.Generator().manual_seed(i); v=(torch.randn(N,generator=g)*1e-3).to(torch.bfloat16)
    md=json.dumps({"delta_norm":float(v.float().norm()),"tokensProcessed":1000,"nodeKey":f"k{i}"}).encode(); p=f"/tmp/n{i}.bin"
    open(p,"wb").write(struct.pack("<I",len(md))+md+v.view(torch.uint16).numpy().tobytes()+struct.pack("<I",0)); return p
print("server lr",s.FL_CONFIG["SERVER_LR"],"accum",s.CROSS_CHECK["TARGET_ACCUM_STEPS"],"momentum",s.outer_momentum(),"merge mode",getattr(s,"CROWDGPT_AGG_MODE","(no online mode in this file)"),"sparse decoder",any("sparse" in k.lower() for k in vars(s)))
P=[mk(1),mk(2)]
print("evaluator registered:",s._REPLAY["evaluate"] is not None)
k,w,f,d=s._cross_check_cohort(P,N); print(f"cross-check of 2 readable deltas: kept {len(k)}, flagged {len(f)}, discarded {len(d)}")
P=[mk(3),mk(4)]; r=s._run_pool_cross_check({"pool_id":"p","deltas":{"a":P[0],"b":P[1]},"clients":{"a":1,"b":2}}); print("whole pool result (None = nothing merged):",r)
