import sys; sys.path[:0]=["/w/pydeps","/w/pydeps2","/w/server"]
import logging, server as s; logging.disable(50)
print({v:s.plausible_loss(v) for v in (3.4,11.9,15.03,27.,39.1,49.8,95.)})
