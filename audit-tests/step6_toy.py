"""Toy online merge: P pools per round, one update per pool (weight 1/P), stale bases, fresh AdamW, real SPK2 + error feedback.
Pools are single-domain like the project's chunks. A duo is one training run uploaded through two different leftovers."""
import sys,os; os.environ["CROWDGPT_UPDATE_POLICY"]="off"; sys.path[:0]=["/w/client","/w/t"]; SEED=int(sys.argv[1])
src=open("/w/t/step4_repeat.py").read(); exec(src[:src.index("def go(")]); torch.set_num_threads(2)
import crowd_sparse as cs, logging; logging.disable(logging.INFO); H=21; P=24; R=8; LAG=3; SLOTS=12; dom=[x[:-200000] for x in a]
fl=lambda m:torch.cat([p.detach().reshape(-1) for n,p in m.named_parameters() if not n.startswith("engram.")])
def go(lr,mom,kind,mode="duo",ilr=1e-3):
    torch.manual_seed(SEED); m=c.SotaGPT("CPU",cpu)
    for n,p in m.named_parameters():
        if p.dim()>1: nn.init.normal_(p,0,.02/(6**.5 if n.endswith(("wo.weight","w3.weight")) else 1))
    G=fl(m).clone(); E=m.engram.table.weight.detach().clone(); N=G.numel(); res=[np.zeros(N,np.float32) for _ in range(2*SLOTS)]; hist=[(G,E)]; prev=torch.zeros(N); v=torch.zeros(N); rng=np.random.RandomState(SEED); dist=[]
    pools=P if mode=="duo" else 2*P; lag=LAG if mode=="duo" else 2*LAG
    for k in range(R*pools):
        b0,e0=hist[max(0,len(hist)-1-lag)]; m.load_base_weights(b0); m.engram.table.weight.data.copy_(e0); ob,oe=c._build_optimizers(m,lr=ilr); d_=dom[rng.randint(3)]
        for s in range(H): x,y=bat(d_,rng,BS); loss(m,x,y).backward(); c._clip_base_grads(m); ob.step(); oe.step(); ob.zero_grad(); oe.zero_grad()
        d=(fl(m)-b0).numpy(); de=m.engram.table.weight.detach()-e0; D=[]
        for sl in ([2*(k%SLOTS),2*(k%SLOTS)+1] if mode=="duo" else [k%(2*SLOTS)]):
            if mode=="duo" and k<SLOTS and sl%2: res[sl]=rng.randn(N).astype(np.float32)*0    # both start empty, as new clients do
            wr=cs.SPK2Writer(N,1/32,residual=res[sl]); wr.feed(d.copy()); i,q=cs.decode_spk2(wr.finish(),N); D.append(torch.zeros(N).index_add_(0,i,q))
            if mode=="duo" and sl%2 and rng.rand()<.3: res[sl][:]=0      # one member restarts now and then, so leftovers differ
        if len(D)==2 and k>=SLOTS: dist.append(((D[0]-D[1]).norm()/min(D[0].norm(),D[1].norm())).item())
        s_=sum(D)/len(D)/pools
        if kind=="server": st=s_+mom*(s_-prev); prev=s_
        else: v=mom*v+s_; st=s_+mom*v
        G=G+lr*st; E=E+lr*de/pools; hist=(hist+[(G,E)])[-(lag+2):]
    m.load_base_weights(G); m.engram.table.weight.data.copy_(E)
    with torch.no_grad(): return np.mean([loss(m,x,y).item() for x,y in ev]),(np.mean(dist) if dist else 0,np.mean(np.array(dist)>.1) if dist else 0)
for nm,ar in (("lr 3, server momentum 0.9 (shipped)",(3,.9,"server")),("lr 3, no momentum",(3,0,"server")),("lr 1, no momentum",(1,0,"server")),("lr 10, no momentum",(10,0,"server")),
  ("lr 0.3, textbook momentum 0.9 (net 3)",(.3,.9,"ema")),("lr 3, textbook momentum 0.9 (net 30)",(3,.9,"ema")),("lr 3, no momentum, unique data instead of duos, same compute",(3,0,"server","uniq"))):
    h,(dd,fr)=go(*ar); print(f"seed {SEED} | {nm} | held-out {h:.4f} | duo distance/norm {dd:.2f}, above legacy 10% limit {fr:.0%}",flush=True)
