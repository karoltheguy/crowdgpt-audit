import urllib.request,struct,json,sys
R="97e5972fcdfad5f0abc57201f1bce2113a96f506"
def rng(fn,a,n):
    r=urllib.request.Request(f"https://huggingface.co/Vxtzq/Crowd-v1.5/resolve/{R}/{fn}",headers={"Range":f"bytes={a}-{a+n-1}","User-Agent":"python"})
    with urllib.request.urlopen(r,timeout=120) as f:
        assert f.status==206; return f.read()
out=sys.argv[1]; d,h,V=1536,2560,151669
blk=2*d+d*1536+2*d*384+d*d+2*d+3*d*h
hdr={}
for fn in("model_bf16.safetensors","engram_bf16.safetensors"):
    n=struct.unpack("<Q",rng(fn,0,8))[0]; j=json.loads(rng(fn,8,n)); print(fn,j); hdr[fn]=8+n
def get(name,off,cnt,fn="model_bf16.safetensors"):
    open(f"{out}/{name}.bf16","wb").write(rng(fn,hdr[fn]+2*off,2*cnt))
for L in(0,11,23):
    o=V*d+L*blk
    get(f"L{L}_ln1",o,2*d); q=o+2*d; get(f"L{L}_wq",q,d*200); wo=q+d*1536+2*d*384; get(f"L{L}_wo",wo,d*200)
    w1=wo+d*d+2*d; get(f"L{L}_w1",w1,d*200); get(f"L{L}_w3",w1+2*d*h,h*200)
get("wte",0,d*2000); get("wte_hi",d*140000,d*2000); get("engram",0,d*2000,"engram_bf16.safetensors"); get("engram_hi",d*140000,d*2000,"engram_bf16.safetensors")
