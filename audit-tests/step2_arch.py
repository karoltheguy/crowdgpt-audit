import sys, os, math, ast, types
os.environ["CROWDGPT_UPDATE_POLICY"]="off"
sys.path.insert(0,"/w/client")
import torch, torch.nn as nn, torch.nn.functional as F
import client as c
print("torch",torch.__version__)
real={k:getattr(c,k) for k in ("VOCAB_SIZE","DIM","N_LAYERS","N_HEADS","N_KV_HEADS","HEAD_DIM","MLP_HIDDEN","ENG_NUM_BUCKETS")}
# server pure functions without importing server.py
src=open("/w/server/server.py").read(); tree=ast.parse(src)
want={"calculate_model_size","flat_ln_slices","flat_residual_out_slices","residual_init_gain"}
ns={"math":math,"torch":torch}
for n in tree.body:
    if isinstance(n,ast.FunctionDef) and n.name in want: exec(compile(ast.Module([n],[]),"server","exec"),ns)
cfg=c.MODEL_CONFIG
# 1 layout at real size, meta tensors
with torch.device("meta"):
    blk=c.Block(); ln=nn.LayerNorm(c.DIM)
names=[(n,tuple(p.shape)) for n,p in blk.named_parameters()]
off=c.VOCAB_SIZE*c.DIM; pos={}
for i in range(c.N_LAYERS):
    for n,s in names: pos[(i,n)]=(off,math.prod(s)); off+=math.prod(s)
lnf=off; off+=2*c.DIM
print("1 layout total",off,"server",ns["calculate_model_size"](cfg),off==ns["calculate_model_size"](cfg)); print("  block order",[n for n,_ in names])
ls={(o,n) for o,n,_ in ns["flat_ln_slices"](cfg)}
mine={pos[(i,n)] for i in range(c.N_LAYERS) for n,_ in names if n.startswith("ln_")}|{(lnf,c.DIM),(lnf+c.DIM,c.DIM)}
print("  LN slices match",ls==mine)
print("  residual slices match",set(ns["flat_residual_out_slices"](cfg))=={pos[(i,n)] for i in range(c.N_LAYERS) for n in("attn.wo.weight","mlp.w3.weight")})
# tiny model
for k,v in dict(VOCAB_SIZE=500,DIM=64,N_LAYERS=3,N_HEADS=4,N_KV_HEADS=2,HEAD_DIM=16,MLP_HIDDEN=96,ENG_NUM_BUCKETS=777).items(): setattr(c,k,v)
cpu=torch.device("cpu"); torch.manual_seed(0)
def mk():
    m=c.SotaGPT("CPU",cpu)
    for n,p in m.named_parameters():
        if p.dim()>1: nn.init.normal_(p,0,.02)
    return m
m=mk(); on=[n for n,_ in m.named_parameters()]
print("2 named_parameters head",on[:4],"tied",m.wte.weight is m.lm_head.weight, "lm_head listed",any("lm_head" in n for n in on))
T=96; x=torch.randint(0,500,(2,T)); 
for p in m.parameters():
    if p.dim()>1: p.data.mul_(5)
with torch.no_grad():
    base=m(x); worst=0; seen=1e9
    for t in (1,17,50,95):
        x2=x.clone(); x2[:,t]=(x2[:,t]+7)%500; o=m(x2)
        worst=max(worst,(o[:,:t]-base[:,:t]).abs().max().item()); seen=min(seen,(o[:,t]-base[:,t]).abs().max().item())
print("3 causality: max change before edited token",worst,"| min change at it",seen)
# attention vs independent reference
a=m.blocks[0].attn; h=torch.randn(2,T,64); cos,sin=m.freqs_cos_cpu,m.freqs_sin_cpu
def ref(a,h):
    B,T,_=h.shape; nh,nk,d=4,2,16
    q=a.wq(h).view(B,T,nh,d); k=a.wk(h).view(B,T,nk,d).repeat_interleave(nh//nk,2); v=a.wv(h).view(B,T,nk,d).repeat_interleave(nh//nk,2)
    th=torch.arange(T)[:,None]*10000.0**(-torch.arange(0,d,2)/d)
    def rot(z):
        zc=torch.complex(z[...,:d//2],z[...,d//2:]); zc=zc*torch.polar(torch.ones_like(th),th)[None,:,None,:]
        return torch.cat([zc.real,zc.imag],-1)
    q,k=rot(q),rot(k); s=torch.einsum("bihd,bjhd->bhij",q,k)/d**.5
    s=s.masked_fill(torch.triu(torch.ones(T,T,dtype=bool),1),-1e30).softmax(-1)
    return a.wo(torch.einsum("bhij,bjhd->bihd",s,v).reshape(B,T,-1))
with torch.no_grad():
    r=ref(a,h); g=a(h,cos,sin); s0=c._SDPA_GQA; c._SDPA_GQA=False; e=a(h,cos,sin); c._SDPA_GQA=s0
    B=2; q=a.wq(h).view(B,T,4,16).transpose(1,2); k=a.wk(h).view(B,T,2,16).transpose(1,2); v=a.wv(h).view(B,T,2,16).transpose(1,2)
    ct,st=cos[:,:,:T],sin[:,:,:T]; q=q*ct+c.rotate_half(q)*st; k=k*ct+c.rotate_half(k)*st
    ex=lambda t:t.repeat_interleave(2,1); ch=a.wo(a._chunked_attn(q,ex(k),ex(v),T,cs=32).transpose(1,2).reshape(B,T,64))
print("4 attention vs independent reference: gqa(%s)"%s0,(g-r).abs().max().item(),"expanded",(e-r).abs().max().item(),"chunked",(ch-r).abs().max().item(),"scale",r.abs().mean().item())
# loss and grads vs plain
m=mk(); y=torch.randint(0,500,(2,T))
def grads(m): return {n:(p.grad.to_dense().clone() if p.grad.is_sparse else p.grad.clone()) for n,p in m.named_parameters()}
l0=F.cross_entropy(m(x,use_ckpt=False).reshape(-1,500),y.reshape(-1)); l0.backward(); g0=grads(m); m.zero_grad()
for lc in (32,96):
    l,_=c._fwl(m,x,y,T,False,None,loss_chunk=lc); l.backward(); g1=grads(m); m.zero_grad()
    print("5 loss_chunk",lc,"loss diff",abs(l.item()-l0.item()),"max rel grad diff",max(((g1[n]-g0[n]).norm()/(g0[n].norm()+1e-12)).item() for n in g0))
l,_=c._fwl(m,x,y,T,False,None,loss_chunk=64); print("  uneven chunks (T=96,chunk 64) loss diff",abs(l.item()-l0.item())); m.zero_grad()
print("  init loss",l0.item(),"ln(V)",math.log(500))
px=torch.cat([torch.zeros_like(x[:,:1]),x[:,:-1]],1); hi=((px*1000003+x)%777).unique()
t=g0["engram.table.weight"].norm(dim=1); print("6 engram rows with grad",int((t>0).sum()),"expected",len(hi),"match",set(t.nonzero().flatten().tolist())==set(hi.tolist()))
with torch.no_grad():
    b=m.blocks[0]; print("7 streamed block == direct",(c._streamed_block(b,cpu,None,h,cos,sin,True)-b(h,cos,sin)).abs().max().item())
lb,_=c._fwl(m,x,y,T,True,torch.bfloat16,loss_chunk=32); print("8 bf16 autocast loss",lb.item(),"fp32",l0.item())
# evaluator parity
try:
    import hivemind_loss_check as hl
    print("9 evaluator module names",[n for n in dir(hl) if "odel" in n or "rowd" in n.lower()])
except Exception as ex_: print("9 evaluator import",ex_)
# seed identity
torch.manual_seed(42); A=(torch.randn(20_000_000)*.02); torch.manual_seed(42); Bq=(torch.randn(11_000_000)*.02)
print("10 same seed, different lengths: identical prefix",bool(torch.equal(A[:10_999_000],Bq[:10_999_000]))); del A,Bq
# residual growth at real width
for k,v in real.items(): setattr(c,k,v)
cm,sm=c.precompute_freqs(96,2048,cpu)
for mode,gain in (("unscaled",1.0),("scaled 1/sqrt(2L)",ns["residual_init_gain"](cfg))):
    torch.manual_seed(1); z=torch.randn(1,64,1536)*.02*2**.5; s=[z.norm(dim=-1).mean().item()]
    with torch.no_grad():
        for i in range(24):
            b=c.Block()
            for n,p in b.named_parameters():
                if p.dim()>1: nn.init.normal_(p,0,.02*(gain if n in("attn.wo.weight","mlp.w3.weight") else 1))
            z=b(z,cm,sm); s.append(z.norm(dim=-1).mean().item()); del b
    print("11 residual norm",mode,[round(v,1) for v in (s[0],s[1],s[6],s[12],s[24])])
