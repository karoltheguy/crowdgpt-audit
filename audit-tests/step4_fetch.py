"""Public HF data only: chunk sizes, then a 1 MiB slice from the same random offset rule as the client, for 96 chunks."""
import json,sys,urllib.request,random,os,re
from concurrent.futures import ThreadPoolExecutor
out=sys.argv[1]; os.makedirs(out,exist_ok=True); R="Vxtzq/CrowdGPT"; UA={"User-Agent":"python-urllib"}
url=f"https://huggingface.co/api/datasets/{R}/tree/main/chunks?limit=1000"; sizes={}
while url:
    r=urllib.request.urlopen(urllib.request.Request(url,headers=UA),timeout=60)
    for x in json.load(r): sizes[x["path"]]=(x["size"],(x.get("lfs") or {}).get("oid"))
    m=re.search(r'<([^>]+)>; rel="next"',r.headers.get("Link") or ""); url=m.group(1) if m else None
json.dump(sizes,open(out+"/sizes.json","w")); idx=sorted(sizes); print(len(idx))
rng=random.Random(0); n=len(idx); pick=[idx[int((i+rng.random())*n/96)] for i in range(96)]; SS=10<<20
def get(p):
    sz=sizes[p][0]; off=rng.randrange(max(1,sz//SS))*SS; f=f"{out}/{os.path.basename(p)}.{off}"
    try:
        b=urllib.request.urlopen(urllib.request.Request(f"https://huggingface.co/datasets/{R}/resolve/main/{p}",headers={**UA,"Range":f"bytes={off}-{off+(1<<20)-1}"}),timeout=120).read(); open(f,"wb").write(b); return len(b)
    except Exception as e: return str(e)
with ThreadPoolExecutor(6) as ex: r=list(ex.map(get,pick))
print(sum(x==1<<20 for x in r),"ok",[x for x in r if x!=1<<20][:5])
