import json,urllib.request,re
u="https://huggingface.co/api/models/Vxtzq/Crowd-v1.5/commits/main?limit=100"; out=[]; n=0
while u and n<60:
    r=urllib.request.urlopen(u,timeout=60); L=json.load(r); n+=1
    out+=[(c["id"],c["date"],c["title"]) for c in L if c["title"].startswith("Update step")]
    m=re.search(r'<([^>]+)>; rel="next"',r.headers.get("Link","")); u=m.group(1) if m else None
print(n,"pages",len(out))
for o in out: print(o[0][:12],o[1][:16],o[2])
json.dump(out,open("live/weights_commits.json","w"))
