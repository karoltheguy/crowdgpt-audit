"""Toy: 4 synchronous workers, fresh AdamW, real SPK2 codec and real engram row selection; no outer momentum."""
import sys,os; os.environ["CROWDGPT_UPDATE_POLICY"]="off"; sys.path[:0]=["/w/client","/w/t"]
src=open("/w/t/step4_repeat.py").read(); exec(src[:src.index("def go(")])
import crowd_sparse as cs, logging; logging.disable(logging.INFO); W=4; H=21; R=30
fl=lambda m:torch.cat([p.detach().reshape(-1) for n,p in m.named_parameters() if not n.startswith("engram.")])
def go(base,eng,seed,lr=1e-3):
    torch.manual_seed(seed); m=c.SotaGPT("CPU",cpu)
    for n,p in m.named_parameters():
        if p.dim()>1: nn.init.normal_(p,0,.02/(6**.5 if n.endswith(("wo.weight","w3.weight")) else 1))
    G=fl(m).clone(); E=m.engram.table.weight.detach().clone(); N=G.numel(); res=[np.zeros(N,np.float32) for _ in range(W)]; eres=[torch.zeros_like(E) for _ in range(W)]; rng=np.random.RandomState(seed); sent=tot=0
    for r in range(R):
        D=torch.zeros_like(G); DE=torch.zeros_like(E); cnt=torch.zeros(E.shape[0])
        for w in range(W):
            m.load_base_weights(G); m.engram.table.weight.data.copy_(E); ob,oe=c._build_optimizers(m,lr=lr)
            for s in range(H): x,y=bat(tr,rng,BS); loss(m,x,y).backward(); c._clip_base_grads(m); ob.step(); oe.step(); ob.zero_grad(); oe.zero_grad()
            d=fl(m)-G
            if base=="dense": D+=d/W
            else:
                wr=cs.SPK2Writer(N,1/32,residual=res[w] if base=="spk2+ef" else None); wr.feed(d.numpy()); i,v=cs.decode_spk2(wr.finish(),N); D.index_add_(0,i,v/W); sent+=wr.mass_sent; tot+=wr.mass_in
            de=m.engram.table.weight.detach()-E
            if eng=="all": DE+=de; cnt+=1
            else:
                if eng=="cap+ef": de=de+eres[w]
                ix,_,_=c._engram_select_rows(de.abs().sum(1)); DE[ix]+=de[ix]; cnt[ix]+=1
                if eng=="cap+ef": eres[w]=de.clone(); eres[w][ix]=0
        G=G+D; E=E+DE/cnt.clamp_min(1)[:,None]
    m.load_base_weights(G); m.engram.table.weight.data.copy_(E)
    with torch.no_grad(): return np.mean([loss(m,x,y).item() for x,y in ev]),sent/max(tot,1e-9)
if __name__=="__main__":
    for b,e in (("dense","all"),("spk2+ef","all"),("spk2 no ef","all"),("spk2+ef","cap"),("spk2+ef","cap+ef"),("dense","cap")):
        q=np.array([go(b,e,s) for s in (1,2)]); print(f"base {b:11s} engram {e:7s} held-out {q[:,0].mean():.4f}  seeds {np.round(q[:,0],4)}  share of |delta| sent {q[:,1].mean():.1%}",flush=True)
