"""Held-out loss of one live snapshot on CPU, one layer at a time (low memory). Usage: step7_heldout.py <weights folder> <label> [no-engram|random-engram]"""
import sys,os,json,struct,glob,time; os.environ["CROWDGPT_UPDATE_POLICY"]="off"; sys.path[:0]=["/w/client"]
import numpy as np, torch, torch.nn.functional as F, client as c
from crowdgpt_ng.eval import load_manifest, sample_windows, verify_shards
torch.set_grad_enabled(False); torch.set_num_threads(4); D=sys.argv[1]; lab=sys.argv[2]; em=sys.argv[3] if len(sys.argv)>3 else "engram"; T=1024
def st(p):
    n=struct.unpack("<Q",open(p,"rb").read(8))[0]; h=json.loads(open(p,"rb").read(8+n)[8:]); (k,v),=[(k,v) for k,v in h.items() if k!="__metadata__"]; assert v["dtype"]=="BF16"; return np.memmap(p,np.uint16,"r",8+n+v["data_offsets"][0])
g=lambda m,a,n:torch.from_numpy(np.array(m[a:a+n])).view(torch.bfloat16).float()
B=st(D+"/model_bf16.safetensors"); E=st(D+"/engram_bf16.safetensors"); assert len(B)==c.EXPECTED_MODEL_SIZE and len(E)==c.EXPECTED_ENGRAM_SIZE
man=load_manifest("/w/client/eval/ng-eval-v1/manifest.json"); ps=verify_shards(man,"/w/client"); win=[]; dom=[]
for w in sample_windows(man,12,seed=0): win.append(np.fromfile(ps[w.shard],np.uint32,T+1,offset=w.offset*4)); dom.append("ng-eval-v1")
rng=np.random.RandomState(7)
fs=sorted(f for f in glob.glob("/w/hf4/s/*") if os.path.getsize(f)>=1<<20 and os.path.getsize(f)%4==0); fs=[fs[i] for i in sorted(rng.permutation(len(fs))[:36])]
for f in fs: a=np.fromfile(f,np.uint32); o=rng.randint(0,len(a)-T-1); win.append(a[o:o+T+1]); dom.append("corpus")
X=torch.from_numpy(np.stack(win).astype(np.int64)); x,y=X[:,:-1],X[:,1:]; dom=np.array(dom); assert int(X.max())<c.VOCAB_SIZE; t0=time.time(); d=c.DIM
V=c.VOCAB_SIZE; wte=g(B,0,V*d).view(V,d); h=F.embedding(x,wte)
if em!="no-engram":
    px=torch.cat([torch.zeros_like(x[:,:1]),x[:,:-1]],1); hi=(px*1000003+x)%c.ENG_NUM_BUCKETS; uq,inv=torch.unique(hi.reshape(-1),return_inverse=True)
    R=torch.randn(len(uq),d,generator=torch.Generator().manual_seed(1))*.02 if em=="random-engram" else torch.stack([g(E,int(i)*d,d) for i in uq]); h=h+R[inv].view(*x.shape,d)
del wte; o=V*d; cos,sin=c.precompute_freqs(c.HEAD_DIM,c.MAX_SEQ_LEN,torch.device("cpu")); blk=c.Block()
for L in range(c.N_LAYERS):
    for n,p in blk.named_parameters(): p.data.copy_(g(B,o,p.numel()).view(p.shape)); o+=p.numel()
    for i in range(0,len(h),4): h[i:i+4]=blk(h[i:i+4],cos,sin,True)
ln=torch.nn.LayerNorm(d)
for p in ln.parameters(): p.data.copy_(g(B,o,p.numel())); o+=p.numel()
assert o==len(B); wte=g(B,0,V*d).view(V,d); out=np.array([np.mean([F.cross_entropy(F.linear(ln(h[i,j:j+256]),wte),y[i,j:j+256]).item() for j in range(0,T,256)]) for i in range(len(h))])
print("RESULT "+json.dumps({"label":lab,"engram":em,"sec":round(time.time()-t0),"eval":round(out[dom=="ng-eval-v1"].mean(),4),"corpus":round(out[dom=="corpus"].mean(),4),"windows":[round(v,4) for v in out]}),flush=True)
