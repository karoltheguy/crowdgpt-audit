S=${S:?set S to your work folder}
one(){ podman run --rm --network=none --memory=900m --security-opt label=disable --entrypoint python -v $S/w:/w -e HOME=/tmp -e OMP_NUM_THREADS=1 localhost/crowdgpt:cpu /w/t/step9_rounds.py $1 > $S/r9_$1.log 2>&1; }
export -f one; export S; printf '%s\n' merge mosaic dust dustmove mtp mtpfix solo relora backprop | xargs -P 4 -I{} bash -c 'one {}'
