S=${S:?set S to your work folder}; W=$S/w; C=$HOME/.cache/crowdgpt-audit-step7; mkdir -p $C
run(){ podman run --rm --network=none --memory=3200m --security-opt label=disable --entrypoint python -v $W:/w -v $C:/m:ro -e HOME=/tmp localhost/crowdgpt:cpu /w/t/step7_heldout.py /m "$@" 2>&1 | grep -E "RESULT|Error|error|assert|File" ; }
for p in 4243ea15c56e:1510 c1b5ce8802ed:1209 8f8cc494e045:668 85dd6526f0d9:378 f439d9220123:48; do r=${p%%:*}; s=${p##*:}
 full=$(python3 -I -c "import json;print([c[0] for c in json.load(open('$S/live/weights_commits.json')) if c[0].startswith('$r')][0])")
 for f in model_bf16.safetensors engram_bf16.safetensors; do curl -sfL --retry 3 -o $C/$f https://huggingface.co/Vxtzq/Crowd-v1.5/resolve/$full/$f || echo "download failed $s $f"; done
 run $s; if [ $s = 1510 ]; then run $s random-engram; run $s no-engram; fi
 rm -f $C/*.safetensors
done; rmdir $C
