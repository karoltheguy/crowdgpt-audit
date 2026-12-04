import json,sys,collections,statistics as st
D=sys.argv[1]; E=json.load(open(D+"/public_log.json"))["events"]
T=collections.defaultdict(list)
for e in E: T[e["type"]].append(e)
for k in T: print(k,json.dumps(T[k][-1])[:700])
A=T["aggregation"]; w=[sum(json.loads(a["poolWeights"])) for a in A]
print("\nspan",A[0]["t"],A[-1]["t"],"steps",A[0]["step"],A[-1]["step"])
q=lambda x:[round(v,5) for v in (min(x),st.median(x),st.mean(x),max(x))]
print("pool weight min/med/mean/max",q(w)); print("sum of weights in window",sum(w))
print("zero-weight updates",sum(x==0 for x in w))
print("applied per update",collections.Counter(a["applied"] for a in A),"rejected",sum(a["rejected"] for a in A),"clipped",sum(a.get("clipped",0) or 0 for a in A))
print("lr set",min(a["lr"] for a in A),max(a["lr"] for a in A),"momentum",collections.Counter(a["outerMomentum"] for a in A))
print("norm first/last",A[0]["norm"],A[-1]["norm"])
print("gate",collections.Counter((g["level"],g["measured"]) for g in T["objective_gate"]))
P=T["pool_passed"]; print("pool_passed survivors",collections.Counter((p["submitted"],p["survivors"],p["power_solo"]) for p in P))
print("pool_start clients",collections.Counter((p.get("clients"),p.get("power_solo")) for p in T["pool_start"]), "steps",q([p["steps"] for p in T["pool_start"]]))
# updates between a pool's start and its pass = staleness of its base
import bisect
at=[a["ts"] for a in A]; s0={p["pool"]:p["ts"] for p in T["pool_start"]}
stale=[bisect.bisect(at,p["ts"])-bisect.bisect(at,s0[p["pool"]]) for p in P if p["pool"] in s0]
print("updates applied while a pool trained",q(stale),"n",len(stale))
per=collections.Counter()
for r in T["round_end"]: print(r)
L=json.load(open(D+"/loss_history.json"))["rounds"]; print(len(L),L[-1])
for r in L[-60:]: print(r["t"],r["round"],r["step"],r["loss"],r["lossMin"],r["lossMax"],r["deltas"],r["tokens"])
