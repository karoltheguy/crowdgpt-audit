import json,numpy as np,os
sn=json.load(open("/c/snap.json")); S=sorted(map(int,sn)); names=sorted({f.split("_",1)[1] for f in os.listdir("/c/sl")})
def ld(s,k): return (np.fromfile(f"/c/sl/{s}_{k}",dtype=np.uint16).astype(np.uint32)<<16).view(np.float32)
D={k:{s:ld(s,k) for s in S} for k in names}; mats=[k for k in names if k[0]=="L"]; rms=lambda x:float(np.sqrt((x.astype(np.float64)**2).mean()))
cat=lambda s,ks:np.concatenate([D[k][s] for k in ks])
tok={}; c=0
for x in json.load(open("/c/loss_history.json"))["rounds"]: c+=x["tokens"] or 0; tok[x["step"]]=(c/1e9,x["loss"])
print("RMS movement, units 1e-4 (inner lr 1e-4 = 1 unit per AdamW step at most). bf16 rounding noise about 0.5 unit")
print("step  date   cumB  loss | matrices: move since prev, from step1, cos(move,prev move), cos(move, dist from step1) | %weights changed | wte_common wte_rare engram move since prev")
pm=None
for a,b in zip(S,S[1:]):
    A,B=cat(a,mats),cat(b,mats); m=B-A; f=B-cat(S[0],mats); co=lambda x,y:float(np.dot(x.astype(np.float64),y)/(np.linalg.norm(x.astype(np.float64))*np.linalg.norm(y.astype(np.float64))+1e-30))
    t=tok.get(b,(float("nan"),float("nan")))
    print(f"{b:5d} {sn[str(b)][1][5:16]} {t[0]:5.2f} {t[1]:5.2f} | {rms(m)*1e4:6.2f} {rms(f)*1e4:7.2f} {co(m,pm) if pm is not None else 0:6.2f} {co(m,A-cat(S[0],mats)) if a!=S[0] else 0:6.2f} | {100*(m!=0).mean():5.1f} | "+" ".join(f"{rms(D[k][b]-D[k][a])*1e4:6.2f}" for k in("wte_common","wte_rare","engram")))
    pm=m
print("\nper layer, net move: steps 1->48, 94->668, 1209->1686, and total; rms of the weights at 1686")
for k in names:
    q=lambda a,b:rms(D[k][b]-D[k][a])*1e4
    print(f"{k:11s} {q(1,48):7.2f} {q(94,668):7.2f} {q(1209,1686):7.2f} {q(1,1686):7.2f} | {rms(D[k][1686])*1e4:7.1f}")
