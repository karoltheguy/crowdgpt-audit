import json,sys,math,statistics as s
R=[json.loads(l[7:]) for l in open(sys.argv[1]) if l.startswith("RESULT")]
W={(r["label"],r["engram"]):r["windows"] for r in R}; n=len(next(iter(W.values()))); ne=n-36
print("windows",n,"eval",ne,"corpus 36")
def d(a,b,n1,n2):
    for nm,sl in (("eval",slice(0,ne)),("corpus",slice(ne,n))):
        x=[p-q for p,q in zip(W[b][sl],W[a][sl])]; print(f"{n1:>8} -> {n2:<14} {nm:6} {s.mean(x):+.4f} se {s.stdev(x)/math.sqrt(len(x)):.4f} better {sum(v<0 for v in x)}/{len(x)}")
e="engram"; L=["48","378","668","1209","1510"]
for a,b in list(zip(L,L[1:]))+[("48","1510")]: d((a,e),(b,e),a,b)
for m in ("random-engram","no-engram"): d(("1510",e),("1510",m),"1510",m)
