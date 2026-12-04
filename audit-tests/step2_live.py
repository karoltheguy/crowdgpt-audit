import torch,numpy as np,math,os,sys
P="/w/hf/"
def L(n): return torch.from_numpy(np.fromfile(P+n+".bf16",dtype=np.int16).copy()).view(torch.bfloat16).float()
V,d,h=151669,1536,2560; blk=2*d+d*1536+2*d*384+d*d+2*d+3*d*h
print("rms of live weights (init 0.02 unscaled, 0.0029 scaled for wo/w3)")
for l in(0,11,23): print(" layer",l,{k:round(L(f"L{l}_{k}").pow(2).mean().sqrt().item(),5) for k in("wq","wo","w1","w3")},"ln1.w mean",round(L(f"L{l}_ln1")[:d].mean().item(),3))
torch.manual_seed(42); need=V*d+blk; z=torch.randn(need)*.02
cor=lambda a,b: torch.corrcoef(torch.stack([a,b]))[0,1].item()
o=V*d; q=o+2*d; wo=q+d*1536+2*d*384; w1=wo+d*d+2*d; w3=w1+2*d*h
for n,a in(("wte",0),("wte_hi",d*140000),("L0_wq",q),("L0_wo",wo),("L0_w1",w1),("L0_w3",w3)):
    t=L(n); i=z[a:a+t.numel()]; s=(t*i).sum()/(i*i).sum(); print(" corr with seed-42 init",n,round(cor(t,i),4),"slope",round(s.item(),4))
for n,a in(("engram",0),("engram_hi",d*140000)):
    t=L(n); print(" engram slice",n,"corr with seed-42 draw",round(cor(t,z[a:a+t.numel()]),4),"rms",round(t.pow(2).mean().sqrt().item(),5))
print(" live engram vs live wte, same rows",round(cor(L("engram"),L("wte")),4),round(cor(L("engram_hi"),L("wte_hi")),4)); del z
B=227865; allb=[]
for i in(0,1500,4000):
    t=np.fromfile(f"{P}chunk{i}.bin",dtype=np.uint32).astype(np.int64); n=len(t)//2049; t=t[:n*2049].reshape(n,2049); print(" data chunk",i,"max id",t.max(),"windows",n)
    x=t[:,:-1]; allb.append((x[:,:-1]*V+x[:,1:]).ravel())
b=np.concatenate(allb); u,c=np.unique(b,return_counts=True); hh=((u//V)*1000003+u%V)%B
tot=np.bincount(hh,weights=c,minlength=B); top=np.zeros(B); np.maximum.at(top,hh,c); num=np.bincount(hh,minlength=B)
print("bigram occurrences",len(b),"distinct",len(u),"buckets used",(num>0).mean().round(3),"distinct bigrams per bucket",round(num.mean(),2))
print("share of occurrences that are the main bigram of their bucket",round(top.sum()/tot.sum(),3),"| random-hash baseline:",end=" ")
r=np.random.default_rng(0).integers(0,B,len(u)); t2=np.zeros(B); np.maximum.at(t2,r,c); print(round(t2.sum()/c.sum(),3))
# evaluator parity, tiny config
os.environ["CROWDGPT_UPDATE_POLICY"]="off"; sys.path.insert(0,"/w/client"); import client as c_, hivemind_loss_check as hl
cf=dict(VOCAB_SIZE=500,DIM=64,N_LAYERS=3,N_HEADS=4,N_KV_HEADS=2,HEAD_DIM=16,MLP_HIDDEN=96,ENG_NUM_BUCKETS=777)
for k,v in cf.items(): setattr(c_,k,v)
m=c_.SotaGPT("CPU",torch.device("cpu")); e=hl.CrowdV1(dict(hl.CROWD_V1_CONFIG,vocabSize=500,dim=64,nLayers=3,nHeads=4,nKvHeads=2,headDim=16,mlpHidden=96,engramBuckets=777))
for p in m.parameters():
    if p.dim()>1: torch.nn.init.normal_(p,0,.1)
r=e.load_state_dict(m.state_dict(),strict=False); x=torch.randint(0,500,(2,64))
print("evaluator load missing",r.missing_keys)
try:
    out=e(x); out=out[0] if isinstance(out,tuple) else out; a=m(x)
    if out.shape!=a.shape: out=out@m.lm_head.weight.T
    print("evaluator vs client max logit diff",(out-a).abs().max().item(),"scale",a.abs().mean().item())
except Exception as ex: print("evaluator forward:",type(ex).__name__,ex)
