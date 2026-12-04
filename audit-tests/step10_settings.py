import sys,re; sys.path[:0]=["/w/pydeps","/w/pydeps2","/w/server"]
import logging, server as s; logging.disable(50)
for n in ("CROSS_CHECK","FL_CONFIG","MATCHMAKING","HARDEN","DATASET_CONFIG","MODEL_CONFIG","POWER"): print(n,{k:v for k,v in getattr(s,n,{}).items() if not any(x in k.upper() for x in("TOKEN_","SECRET","LOSS_CHECK_TOKEN","LOSS_CHECK_URL","HF_"))})
print({k:getattr(s,k,None) for k in("CROWDGPT_AGG_MODE","CROWDGPT_OUTER_MOMENTUM","CROWDGPT_GATE_FALLBACK","INIT_MODE","CLIENT_CODEC","CLIENT_SPARSE_FRAC","ROUND_WEIGHT_BUDGET","UNVERIFIED_POOL_WEIGHT","MODEL_SIZE","ENG_PARAMS")})
print("lr at steps 0,1510,50000",s._server_lr(0),s._server_lr(1510),s._server_lr(50000))
