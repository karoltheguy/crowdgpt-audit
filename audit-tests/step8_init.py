import sys,math; sys.path.insert(0,"/w/server"); import server as s, logging; logging.disable(50)
cfg=dict(s.MODEL_CONFIG); print({k:v for k,v in cfg.items() if not isinstance(v,(list,dict))})
small=dict(cfg); 
for k in list(small):
    if k in("vocabSize","vocab_size"): small[k]=4000
for mode in("ln_identity","flat"):
    w=s.build_init_weights(small,mode=mode); print("params",w.numel(),mode,"measured",round(s.flat_norm(w),3),"expected",round(s.expected_init_norm(small,mode=mode),3)); del w
print("full-size expected ln_identity",s.expected_init_norm(cfg,mode="ln_identity"))
