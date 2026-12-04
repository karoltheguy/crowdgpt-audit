import urllib.request,sys
for i in (0,1500,4000):
    u=f"https://huggingface.co/datasets/Vxtzq/CrowdGPT/resolve/main/chunks/chunk_{i:04d}.bin"
    h=urllib.request.urlopen(urllib.request.Request(u,method="HEAD",headers={"User-Agent":"python"}),timeout=60); print(i,"chunk bytes",h.headers.get("content-length"))
    r=urllib.request.Request(u,headers={"Range":f"bytes=0-{10*1024*1024-1}","User-Agent":"python"})
    open(f"{sys.argv[1]}/chunk{i}.bin","wb").write(urllib.request.urlopen(r,timeout=180).read())
