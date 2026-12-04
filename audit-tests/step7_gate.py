"""Does the server's loss gate run? Real round_watchdog, real pool completion, small vectors, stubbed evaluator."""
import time,threading
real=time.sleep; MAIN=threading.main_thread(); hook=[None]
def _sleep(x):  # the server starts background loops; park them so only the test drives the watchdog
    if threading.current_thread() is not MAIN: threading.Event().wait()
    return hook[0](x) if hook[0] else real(x)
time.sleep=_sleep
src=open("/w/t/step6_server.py").read(); exec(src[:src.index("# 1 momentum")].rsplit("\n",1)[0] if "# 1 momentum" in src else src)
s.ENG_PARAMS=B*D; calls={"eval":0,"ckpt":0}; s.handle_checkpoints=lambda:calls.__setitem__("ckpt",calls["ckpt"]+1)
Q=[]; s._query_evaluator=lambda step,cand:(calls.__setitem__("eval",calls["eval"]+1),Q.pop(0) if Q else 3.0)[1]
pub=[]; s.PUB.end_round=lambda rnd,step,ok,heldout=None:(pub.append(heldout),{"loss":None})[1]
for k in("save_dataset_state","_persist_round_state","update_and_save_status","_publish_round_record"): setattr(s,k,lambda *a,**k:None)
class Stop(BaseException): pass
def one_round(npools=1):
    for j in range(npools):
        pid=f"p{j}_{cnt[0]}"; a,b=mk()[0],mk()[0]
        s.pools[pid]={"pool_id":pid,"clients":["a","b"],"status":"training","deltas":{"a":a,"b":b},"chunk_idx":0,"round":s.round_state["current_round"],"target_steps":500}
    s.round_state.update(is_aggregating=False,round_start_time=time.time()-1e6); n=[0]
    def sl(t):
        n[0]+=1
        if n[0]>1: raise Stop
    hook[0]=sl
    try: s.round_watchdog()
    except Stop: pass
    finally: hook[0]=None
for agg in("online","round"):
    for mode in("off","log","enforce"):
        s.CROWDGPT_AGG_MODE=agg; s.HARDEN["LOSS_CHECK_MODE"]=mode; calls.update(eval=0,ckpt=0); s.loss_ratchet_state.update(lastAcceptedLoss=None,history=[]); reset(0.0,est=20000.); st=s.global_step
        for r in range(2): one_round(10)
        print(f"merge mode {agg:6s} gate {mode:7s}: after 2 rounds of 10 pools: step +{s.global_step-st}, evaluator calls {calls['eval']}, checkpoint writes {calls['ckpt']}")
print("\nround mode, gate 'log', tolerance",s.HARDEN["LOSS_TOLERANCE"],": what is published as this round's held-out loss")
s.CROWDGPT_AGG_MODE="round"; s.HARDEN["LOSS_CHECK_MODE"]="log"; s.loss_ratchet_state.update(lastAcceptedLoss=None,history=[]); reset(0.0); pub.clear()
for m in(3.0,3.2,None,3.0005):
    Q[:]=[m]; one_round(); h=s.loss_ratchet_state["history"][-1]; print("  measured",m,"-> verdict",h["verdict"],"| published",pub[-1])

print("\nround mode, gate 'enforce': a rejected round, then an accepted one (in-memory stand-in for the checkpoint files)")
import torch
disk={}
def save(*a,**k): disk.update(w=s.global_weights.clone(),e=s.global_engram_weights.clone())
def lw(): s.global_weights=disk["w"].clone(); return True
def le(): s.global_engram_weights=disk["e"].clone(); return True
s.handle_checkpoints=save; s.load_model_weights=lw; s.load_engram_weights=le; s._ensure_rollback_point=lambda: None if disk else save()
s.HARDEN["LOSS_CHECK_MODE"]="enforce"
def seq(m,losses):
    g.manual_seed(5); reset(m); disk.clear(); s.loss_ratchet_state.update(lastAcceptedLoss=2.9,history=[]); tr=[]
    for L in losses:
        b=s.global_weights.clone(); st=s.global_step; Q[:]=[L]; one_round(); tr.append((s.global_weights-b,s.global_step-st,s.loss_ratchet_state["history"][-1]["verdict"]))
    return tr
for m in (0.0,0.9):
    bad=seq(m,[3.5,2.8]); g.manual_seed(5); a=mk()[1],mk()[1],mk()[1],mk()[1]; rej=(a[0]+a[1])/2; good=(a[2]+a[3])/2
    M=torch.stack([rej,good],1); c=torch.linalg.lstsq(M,bad[1][0][:,None]).solution.flatten().tolist()
    print(f"  momentum {m}: round 1 {bad[0][2]}, weights changed {bad[0][0].abs().max():.1e}, step {bad[0][1]:+d} | round 2 {bad[1][2]}, update = {c[1]:+.2f} x its own delta {c[0]:+.2f} x the REJECTED delta")
before=s._outer_grad_buffer().norm().item(); s._OUTER.update(grad=None,rounds=0)  # the reset used by /api/admin/reload_checkpoint (S:6503)
print(f"\nmomentum buffer norm before the admin-reload reset {before:.4f}, after it {s._outer_grad_buffer().norm().item():.4f}")
