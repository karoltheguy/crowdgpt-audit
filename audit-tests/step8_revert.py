"""Norm guard in online mode: what does a revert restore? Real merge code; in-memory stand-in for the checkpoint files."""
src=open("/w/t/step6_server.py").read(); exec(src[:src.index("# 1 momentum")].rsplit("\n",1)[0])
disk={}; saves=[]
def save(*a,**k): disk.update(w=s.global_weights.clone(),e=s.global_engram_weights.clone()); saves.append(s.global_step)
def lw(): s.global_weights=disk["w"].clone(); return True
def le(): s.global_engram_weights=disk["e"].clone(); return True
s.handle_checkpoints=save; s.load_model_weights=lw; s.load_engram_weights=le; s.HARDEN["LOSS_CHECK_MODE"]="off"; print("mode",s.CROWDGPT_AGG_MODE,"checkpoint every",s.AGG_CHECKPOINT_EVERY)
s.HARDEN["MIN_DELTA_NORM"]=0; reset(est=10000.); disk.clear(); save(); W=[s.global_weights.clone()]
for t in range(17): s._ROUND_WEIGHT["applied"]=0.; p,d,_=mk(); ap([(p,1.0)],1000); W.append(s.global_weights.clone())
st=s.global_step; print("after 17 updates: step",st,"checkpoints written at steps",saves)
s._ROUND_WEIGHT["applied"]=0.; p,d,_=mk(scale=.5); ap([(p,1.0)],10000)
m=min(range(len(W)),key=lambda i:(s.global_weights-W[i]).norm().item()); print(f"bad update reverted: step counter {s.global_step}, weights equal those after update {m} (distance {(s.global_weights-W[m]).norm().item():.1e}); momentum buffer norm {s._outer_grad_buffer().norm().item():.1e}")
