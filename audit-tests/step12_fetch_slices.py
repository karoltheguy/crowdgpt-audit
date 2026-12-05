"""Same weight slices from many public snapshots (Range requests only)."""
import json,urllib.request,struct,os,sys
from concurrent.futures import ThreadPoolExecutor
W=json.load(open("commits.json")); want=[1,2,4,8,12,16,20,24,28,32,36,40,44,46,48,49,62,73,94,170,252,378,508,668,830,1003,1151,1209,1310,1414,1510,1614,1686]
by={}
for c in W:
    if c[1]<"2026-11-22": continue
    by.setdefault(int(c[2].split()[2]),c)          # first upload of that step
d,h,V=1536,2560,151669; blk=2*d+d*1536+2*d*384+d*d+2*d+3*d*h; os.makedirs("sl",exist_ok=True)
def rng(r,fn,a,n):
    q=urllib.request.Request(f"https://huggingface.co/Vxtzq/Crowd-v1.5/resolve/{r}/{fn}",headers={"Range":f"bytes={a}-{a+n-1}","User-Agent":"python"})
    for t in range(4):
        try:
            with urllib.request.urlopen(q,timeout=120) as f: assert f.status==206; return f.read()
        except Exception as e: err=e
    raise err
def one(s):
    r=by[s][0]; f="model_bf16.safetensors"; n=struct.unpack("<Q",rng(r,f,0,8))[0]; H=8+n
    parts={"wte_common":(d*1000,d*300),"wte_rare":(d*120000,d*300)}
    for L in(0,6,12,18,23):
        o=V*d+L*blk; q=o+2*d; wo=q+d*1536+2*d*384; w1=wo+d*d+2*d
        parts|={f"L{L}_wq":(q,d*100),f"L{L}_wo":(wo,d*100),f"L{L}_w1":(w1,d*100),f"L{L}_w3":(w1+2*d*h,h*60)}
    for k,(a,c) in parts.items():
        p=f"sl/{s}_{k}"
        if not os.path.exists(p): b=rng(r,f,H+2*a,2*c); open(p,"wb").write(b)
    f="engram_bf16.safetensors"; n=struct.unpack("<Q",rng(r,f,0,8))[0]; p=f"sl/{s}_engram"
    if not os.path.exists(p): b=rng(r,f,8+n+2*d*50000,2*d*300); open(p,"wb").write(b)
    return s
S=[s for s in want if s in by]; print("have",S)
with ThreadPoolExecutor(8) as ex: print("ok",len(list(ex.map(one,S))))
json.dump({s:by[s] for s in S},open("snap.json","w"))
