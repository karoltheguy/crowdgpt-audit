import json,glob,os,collections,hashlib,re,numpy as np
from tokenizers import Tokenizer
D="/w/hf4/s/"; s=json.load(open(D+"sizes.json")); ks=sorted(s); z=np.array([s[k][0] for k in ks]); SS=10<<20
print(f"1 corpus {z.sum()/4e9:.1f} B tokens, {len(z)} chunks, MB min/med/max {z.min()/1e6:.1f}/{np.median(z)/1e6:.1f}/{z.max()/1e6:.1f}; not /4: {(z%4!=0).sum()}; under 10 MiB: {(z<SS).sum()}; identical files {len(z)-len(set(v[1] for v in s.values()))}")
idx=sorted(int(re.search(r'(\d+)\.bin',k)[1]) for k in ks); print("  missing indices",sorted(set(range(idx[-1]+1))-set(idx))[:12],"| slices",int((z//SS).sum()),"mean/chunk",round((z//SS).mean(),1),"| tail never read",f"{(z%SS).sum()/z.sum():.3%}")
tk=Tokenizer.from_file("/w/hf4/tok/tokenizer.json"); EOS=151645
fs=sorted(glob.glob(D+"chunk_*")); rows=[]; sp=collections.Counter(); docs=collections.Counter(); big=0
for f in fs:
    a=np.fromfile(f,dtype=np.uint32); n=int(os.path.basename(f)[6:10]); big=max(big,int(a.max()))
    for t in a[a>=151643]: sp[int(t)]+=1
    e=np.flatnonzero(a==EOS); L=np.diff(e)-1
    for i in range(len(e)-1):
        d=a[e[i]+1:e[i+1]]
        if len(d)>=32: docs[hashlib.md5(d.tobytes()).digest()]+=1
    txt=tk.decode(a[:20000].tolist(),skip_special_tokens=False)
    nonascii=sum(ord(c)>127 for c in txt)/max(1,len(txt)); code=len(re.findall(r"\b(def|return|import|#include|void|public|static|function|const)\b",txt))/len(txt)*1e4; math=len(re.findall(r"\\(frac|boxed|sqrt|cdot|left|text)|\$",txt))/len(txt)*1e4
    chat=len(re.findall(r"<\|im_start\|>|<think>|(?:^|\n)(?:User|Assistant|Human|Question|Answer|Problem|Solution)\s*:",txt))
    rows.append((n,len(e),float(np.median(L)) if len(L) else -1,round(nonascii,3),round(code,1),round(math,1),chat,txt[3000:3110].replace("\n","\\n")))
print("2 max token id",big,"special tokens",{tk.id_to_token(k):v for k,v in sp.most_common()})
print("3 sampled documents>=32 tok",sum(docs.values()),"exact duplicates",sum(v-1 for v in docs.values()))
print("4 chunk | eos in 262k tok | median doc len | nonascii | code/10k | math/10k | chat marks | text")
for r in rows: print(*r,sep=" | ")
print("5 median over chunks of the median document length",np.median([r[2] for r in rows if r[2]>0]),"| chunks with no separator in the sample",[r[0] for r in rows if r[1]==0])
a=np.concatenate([np.fromfile(f,dtype=np.uint32) for f in fs]); print("  documents per 2048-token window on average",round((a==EOS).mean()*2048,2))
