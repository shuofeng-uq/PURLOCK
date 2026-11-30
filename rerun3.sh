#!/usr/bin/env bash
# Learned decoder on the exposed projections (Sec. VI-C, Table VI, Supplementary E) and the
# projection leakage of the ablation variants.  Same DATA / CACHE / RES as run_all.sh.
#   bash rerun3.sh                          # ~1 GPU hour: 3 seeds x (full r=16/32/64, no_dual r=16/32/64, no_lr) decoders
#   EXTRA="--data-on-cpu" bash rerun3.sh    # if the GPU runs out of memory (features stay in CPU RAM)
# Needs cache/c10_r18.pt built with --public cifar100 --keep-images (new_server.sh builds it).
set -uo pipefail
cd "$(dirname "$0")"
CACHE=${CACHE:-./cache}
RES=${RES:-./results}
EXTRA=${EXTRA:-}
mkdir -p "$RES" logs
run() { local name=$1; shift; echo "[$(date +%H:%M:%S)] $name"; "$@" 2>&1 | tee "logs/$name.log"; [[ ${PIPESTATUS[0]} -eq 0 ]] || echo "FAILED: $name"; }

run projection python run_projection_attack.py --cache $CACHE/c10_r18.pt --out $RES/projection_attack.json --tag cifar10 $EXTRA
python make_tables.py --results $RES --out $RES/summary.md
python summarize_projection.py $RES/projection_attack.json | tee $RES/projection_summary.txt
