import json,collections,re,sys,urllib.request
s=json.load(open(sys.argv[1]+"/sizes.json")); g=collections.defaultdict(list)
none=sum(v[1] is None for v in s.values()); print("files without a hash",none)
for k,v in s.items(): g[v[1]].append(int(re.search(r'(\d+)\.bin',k)[1]))
sz={int(re.search(r'(\d+)\.bin',k)[1]):v[0] for k,v in s.items()}
print("unique files",len(g),"unique tokens B",sum(sz[v[0]] for v in g.values())/4e9,"all B",sum(sz.values())/4e9,"group sizes",collections.Counter(len(v) for v in g.values()))
d=collections.Counter(b-a for v in g.values() if len(v)>1 for a,b in zip(sorted(v),sorted(v)[1:])); print("index gaps between copies",d.most_common(8))
dup=sorted(x for v in g.values() if len(v)>1 for x in v); r=[]; 
for x in dup:
    if r and x==r[-1][1]+1: r[-1][1]=x
    else: r.append([x,x])
print("ranges of duplicated indices",r[:25],len(r))
def rd(i,off): 
    q=urllib.request.Request(f"https://huggingface.co/datasets/Vxtzq/CrowdGPT/resolve/main/chunks/chunk_{i:04d}.bin",headers={"User-Agent":"python-urllib","Range":f"bytes={off}-{off+65535}"}); return urllib.request.urlopen(q,timeout=60).read()
ps=[sorted(v) for v in g.values() if len(v)>1]
for p in ps[:: max(1,len(ps)//5)][:5]: print("byte check",p,[rd(p[0],o)==rd(p[1],o) for o in (0,52428800,104857600)])
un=sorted(v for v in (min(x) for x in g.values() if len(x)==1)); bb=rd(un[0],52428800); print("control, two different chunks equal:",bb==rd(un[-1],52428800))
