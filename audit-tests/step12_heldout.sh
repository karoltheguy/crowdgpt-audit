S=${S:?set S}; D=$HOME/.cache/crowdgpt-audit-conv; mkdir -p $D
for p in "$@"; do r=${p%%:*}; s=${p##*:}; full=$(python3 -I -c "import json;print([c[0] for c in json.load(open('$S/conv/commits.json')) if c[0].startswith('$r')][0])")
 for f in model_bf16.safetensors engram_bf16.safetensors; do curl -sfL --retry 3 -o $D/$f https://huggingface.co/Vxtzq/Crowd-v1.5/resolve/$full/$f || echo "download failed $s $f"; done
 podman run --rm --network=none --memory=3200m --security-opt label=disable --entrypoint python -v $S/w:/w -v $D:/m:ro -e HOME=/tmp localhost/crowdgpt:cpu /w/t/step7_heldout.py /m $s 2>&1 | grep -E "RESULT|Error|error|assert|File" >> $S/conv/held.log
 echo "done $s $(date +%T)" >> $S/conv/held.log; rm -f $D/*.safetensors
done; rmdir $D
