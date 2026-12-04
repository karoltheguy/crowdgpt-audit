import sys; sys.path.insert(0,"/w/t")
import step3_round as r, os, torch, logging
import torch.nn.functional as F
logging.disable(logging.WARNING)
c=r.c; real=c._fwl; Wf=r.W0.float()
cos=lambda a,b:F.cosine_similarity(a,b,0).item()
clean,_,_,_=r.run(500,8)
other,_,_,_=r.run(500,8,seed=8)
def inj(at,rebuild):
    n=[0]
    def f(*a,**k):
        n[0]+=1
        if n[0]==at: raise RuntimeError("CUDA out of memory (injected)")
        return real(*a,**k)
    c._fwl=f; o=c._oom_rung_changes_placement
    if rebuild: c._oom_rung_changes_placement=lambda s:True
    w,_,m,l=r.run(500,8); c._fwl=real; c._oom_rung_changes_placement=o
    print(f"OOM at micro-step {at}, optimizer rebuilt={rebuild}: rel diff {r.rel(w,clean,Wf):.3f}, cos {cos(w-Wf,clean-Wf):.4f}, norm ratio {((w-Wf).norm()/(clean-Wf).norm()).item():.3f}, micro-steps reported {m['localSteps']}, rebuilt log {any('rebuilt' in q for q in l)}")
for at in (13,253): 
    for rb in (False,True): inj(at,rb)
print(f"reference: a different pool seed gives cos {cos(other-Wf,clean-Wf):.4f}")
# what resume would do if saving worked (give _MultiOpt the missing methods)
c._MultiOpt.state_dict=lambda s:[o.state_dict() for o in s.opts]
c._MultiOpt.load_state_dict=lambda s,st:[o.load_state_dict(x) for o,x in zip(s.opts,st)]
os.environ["CROWDGPT_UNIT_CHECKPOINT_EVERY"]="8"
class Stop(Exception): pass
def crash(tid):
    n=[0]
    def f(*a,**k):
        n[0]+=1
        if n[0]==25: raise Stop()
        return real(*a,**k)
    c._fwl=f
    try: r.run(40,8,tid=tid)
    except Stop: pass
    c._fwl=real
full,_,_,_=r.run(40,8,tid="a")
crash("b"); w,_,_,l=r.run(40,8,tid="b"); print("HYPOTHETICAL (save patched) resume, same base: rel diff",f"{r.rel(w,full,Wf):.1e}",[q for q in l if "Resumed" in q])
crash("d"); torch.manual_seed(5); W1=(Wf+torch.randn_like(Wf)*(full-Wf).norm()/Wf.numel()**.5).to(torch.bfloat16)
w,_,_,l=r.run(40,8,tid="d",w=W1); d=w-W1.float(); dr=W1.float()-Wf
print("HYPOTHETICAL resume, server base moved: cos(delta,-server movement)",f"{cos(d,-dr):.3f}",[q for q in l if "Resumed" in q])
