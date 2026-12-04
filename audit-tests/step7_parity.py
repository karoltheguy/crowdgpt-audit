"""Is step7_heldout.py's layer-by-layer loss the same as the project's SotaGPT? Tiny model, random weights."""
import sys,os,json,struct,re,io,contextlib; os.environ["CROWDGPT_UPDATE_POLICY"]="off"; sys.path[:0]=["/w/client"]
import torch,torch.nn.functional as F,client as c
for k,v in dict(VOCAB_SIZE=500,DIM=64,N_LAYERS=3,N_HEADS=4,N_KV_HEADS=2,HEAD_DIM=16,MLP_HIDDEN=96,ENG_NUM_BUCKETS=777).items(): setattr(c,k,v)
torch.manual_seed(3); m=c.SotaGPT("CPU",torch.device("cpu"))
for p in m.parameters(): p.data=(torch.randn_like(p)*.1+(1 if p.dim()==1 else 0)).bfloat16().float()
names=[n for n,_ in m.named_parameters()]; print(names[:3],names[-3:])
eng=[p for n,p in m.named_parameters() if "table" in n]; assert len(eng)==1
seen=[];base=[p for n,p in m.named_parameters() if "table" not in n]
os.makedirs("/tmp/m",exist_ok=True)
def w(f,t):
    t=t.bfloat16().view(torch.int16).numpy().tobytes(); h=json.dumps({"t":{"dtype":"BF16","shape":[len(t)//2],"data_offsets":[0,len(t)]}}).encode(); open(f,"wb").write(struct.pack("<Q",len(h))+h+t)
B=torch.cat([p.detach().reshape(-1) for p in base]); E=eng[0].detach().reshape(-1); w("/tmp/m/model_bf16.safetensors",B); w("/tmp/m/engram_bf16.safetensors",E)
c.EXPECTED_MODEL_SIZE=len(B); c.EXPECTED_ENGRAM_SIZE=len(E)
src=open("/w/t/step7_heldout.py").read(); src=src.replace('np.stack(win).astype(np.int64)','np.stack(win).astype(np.int64)%500'); assert "%500" in src
sys.argv=["x","/tmp/m","tiny"]; g={}; exec(src,g)
x,y,out=g["x"],g["y"],g["out"]; m.eval(); ref=[]
with torch.no_grad():
    for i in range(len(x)):
        a=m(x[i:i+1]); a=a[0] if isinstance(a,tuple) else a
        if a.shape[-1]!=500: a=a@m.lm_head.weight.T
        ref.append(F.cross_entropy(a.reshape(-1,500).float(),y[i]).item())
print("max difference per window",max(abs(p-q) for p,q in zip(ref,out)),"mean loss",sum(ref)/len(ref))
