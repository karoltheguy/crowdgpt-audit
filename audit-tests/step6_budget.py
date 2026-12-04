import json,sys
L=json.load(open(sys.argv[1]+"/loss_history.json"))["rounds"]
on=[r for r in L if r["round"]>=450 ]
print("rounds since online merging took hold; share of tokens the weight budget would leave out (est = previous round)")
for a,b in zip(on,on[1:]):
    print(b["t"],b["round"],"updates",b["step"]-a["step"],"tokens M",round(b["tokens"]/1e6),"requested weight",round(b["tokens"]/a["tokens"],2),"left out",f"{max(0,1-a['tokens']/b['tokens']):.0%}","loss",b["loss"])
