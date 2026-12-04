"""pytest plugin: give the server the settings the older tests were written for."""
import os,sys; sys.path.insert(0,"/w/server"); import server as s
s.CROWDGPT_AGG_MODE="round"; s.CROSS_CHECK["TARGET_ACCUM_STEPS"]=32; s.HARDEN["MIN_FREE_DISK_UPLOAD_BYTES"]=0
s.outer_momentum=lambda: s._resolve_outer_momentum(os.environ.get("CROWDGPT_OUTER_MOMENTUM"))
