"""Each opt-in method through the project's real client round: one client, 6 rounds in a row, held-out loss of the uploaded weights."""
import sys,os,time; sys.path[:0]=["/w/t"]
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, step3_round as r; c=r.c
import crowd_mtp as mt, crowd_relora as rl, crowd_dust as du, crowd_paradigm as cp
full=r.raw; hold=full[2_100_000:]; r.raw=full[:2_097_152]; ev=torch.tensor(hold[:400*65].astype(np.int64)).view(400,65); E0=r.E0
H=c.SotaGPT("CPU",r.cpu)
def held(w,e):
    H.load_base_weights(w); H.engram.table.weight.data.copy_(e.view(777,64)); H.eval()
    with torch.no_grad(): return F.cross_entropy(H(ev[:,:-1],use_ckpt=False).reshape(-1,500),ev[:,1:].reshape(-1)).item()
inner=r.orig; eff={}
def spk(model,iw,cfg,fb):   # the weights the client reports to the server, adapters folded in, local heads left out
    L=c._lora_layers(model); out=[]
    for n,p in model.named_parameters():
        if not c._is_server_param(n,L): continue
        x=p.detach().reshape(-1).clone()
        if n.endswith(".base.weight") and n[:-12] in L: x=x+L[n[:-12]].delta_weight().detach().reshape(-1)
        out.append(x)
    eff["w"]=torch.cat(out); eff["e"]=model.engram.table.weight.detach().clone(); r.cap["w"]=eff["w"]; r.cap["e"]=eff["e"]; return inner(model,iw,cfg,fb)
c._spk2_base_block=spk
real_dust=du.dust_step; cnt=[0]
def moving(*a,**k): cnt[0]+=1; return real_dust(*a,step=cnt[0],**k)
def go(name,env,mtp=None,dust=None,steps=240,rounds=6):
    for k in ("CROWDGPT_PARADIGM",): os.environ.pop(k,None)
    os.environ.update(env); c._MTP.update(loaded=True,cfg=mtp); du.dust_step=dust or real_dust; w,e=r.W0,E0; rng=np.random.RandomState(0); t=time.time(); out=[]; rep=[]
    try:
        for k in range(rounds):
            c._SPARSE["residual"]=None; r.E0=e; b=w.float(); a,z,meta,logs=r.run(steps,8,w=w,tid=f"{name}{k}",seed=int(rng.randint(1<<30))); rep.append(meta["loss"]); dn=(a-b).norm().item(); w=a.to(torch.bfloat16); e=z.reshape(-1).to(torch.bfloat16); out.append(held(w.float(),e.float()))
        print(f"{name:44s} held-out {' '.join(f'{v:.3f}' for v in out)} | reported loss, last round {rep[-1]:.2f} | update norm {dn:.3f} | {(time.time()-t)/rounds:.0f}s/round | {[l.strip() for l in logs if 'active' in l or 'attach' in l][:1]}",flush=True)
    except BaseException as ex: print(f"{name:44s} FAILED {type(ex).__name__}: {str(ex)[:200]}",flush=True)
torch.set_num_threads(1); P="CROWDGPT_PARADIGM"; which=sys.argv[1]
ARMS={"backprop":("backprop (default)",{}),"mtp":("MTP 4 tokens, weight 0.2 (as shipped)",{},mt.MTPConfig(4,.2)),"mtpfix":("MTP 4 tokens, weight 0.025 (= 0.2 intended)",{},mt.MTPConfig(4,.025)),
 "solo":("SOLO, 2 modules",{P:"solo"}),"mosaic":("MOSAIC, defaults",{P:"mosaic"}),"relora":("ReLoRA, rank 8",{P:"relora"}),
 "dust":("DUST, population 16 (as shipped)",{P:"dust"}),"dustmove":("DUST, new noise every step",{P:"dust"},None,moving)}
if which in ARMS: go(*ARMS[which],rounds=2 if "dust" in which else 6); sys.exit()
m=nn.Sequential(nn.Linear(16,16)); rl.attach(m,4); rl.merge(m); o=torch.optim.AdamW(rl.trainable_parameters(m),lr=1e-2); x=torch.randn(64,16)
for _ in range(50): o.zero_grad(); (m(x)-x).pow(2).mean().backward(); o.step()
print("ReLoRA merge() followed by a fresh optimizer, 50 steps: total adapter movement",sum(p.abs().sum().item() for p in rl.trainable_parameters(m)))
