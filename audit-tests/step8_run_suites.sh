#!/bin/bash
# one pytest process per file, in a container without network; results in /w/log
cd /w/$1; for f in tests/test_*.py; do b=$(basename $f .py)
 timeout 400 python -m pytest -q -rfEs --tb=short -p no:cacheprovider $f > /w/log/$1.$b.txt 2>&1; echo "$1 $b exit=$? $(tail -1 /w/log/$1.$b.txt)"; done
