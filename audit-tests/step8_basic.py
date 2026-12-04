"""Basic checks with the project's own model, loss and optimizers on a tiny config."""
import sys; sys.path[:0]=["/w/t"]
import numpy as np, torch, torch.nn as nn
import step3_round as r; c=r.c; cpu=r.cpu; SL=64
def fresh():
    torch.manual_seed(1); m=c.SotaGPT("CPU",cpu)
    for n,p in m.named_parameters():
        if p.dim()>1: nn.init.normal_(p,0,.02)
    return m
def batch(n,off=0): a=torch.tensor(r.raw[off:off+n*(SL+1)].astype(np.int64)).view(n,SL+1); return a[:,:-1],a[:,1:]
# 1 overfit one batch
for lr,steps in((1e-3,400),(1e-4,2000)):
    m=fresh(); ob,oe=c._build_optimizers(m,lr=lr); x,y=batch(4); L=[]
    for s in range(steps):
        l,_=c._fwl(m,x,y,SL,False,torch.float32); l.backward(); L.append(l.item()); c._clip_base_grads(m); ob.step(); oe.step(); ob.zero_grad(); oe.zero_grad()
    print(f"1 overfit one batch, lr {lr:g}: loss {L[0]:.3f} -> {L[-1]:.4f} after {steps} steps (uniform guess {np.log(500):.3f})",flush=True)
# 2 causality, trained model so that the attention is not trivial
m.eval(); x,_=batch(2,5000)
with torch.no_grad():
    f=lambda q:m.lm_head(m.forward_features(q,use_ckpt=False)); a=f(x); worst=0; later=0
    for t in(1,10,33,63): z=x.clone(); z[:,t]=(z[:,t]+17)%500; d=(f(z)-a).abs().amax((0,2)); worst=max(worst,d[:t].max().item()); later=max(later,d[t:].max().item())
print(f"2 change a future token: max change in earlier outputs {worst:.1e}, in that token and later ones {later:.2f}")
# 3 accumulation: 8 micro-batches of 2 vs one batch of 16
x,y=batch(16,9000); G=[]
for k in(1,8):
    m=fresh(); m.zero_grad()
    for i in range(k): q=slice(i*16//k,(i+1)*16//k); l,_=c._fwl(m,x[q],y[q],SL,False,torch.float32,ls=1/k); l.backward()
    G.append(torch.cat([(p.grad.to_dense() if p.grad.is_sparse else p.grad).reshape(-1) for p in m.parameters()]))
print(f"3 gradient of 8 accumulated micro-batches vs one full batch: rel. difference {((G[1]-G[0]).norm()/G[0].norm()).item():.1e}")
