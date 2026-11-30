#!/usr/bin/env bash
# Additional runs on top of run_all.sh and rerun.sh (SVHN/SST DP, time series in return mode, CelebA, FHE).
# Same DATA / CACHE / RES as run_all.sh and rerun.sh.
#   bash rerun2.sh               # default blocks: fix dp ts celeba (fhe only on request: bash rerun2.sh fhe)
#   bash rerun2.sh fix ts        # selected blocks
# A failing command no longer stops the whole script; failures are listed at the end and logged in logs/.
set -uo pipefail
cd "$(dirname "$0")"
DATA=${DATA:-./data}
CACHE=${CACHE:-./cache}
RES=${RES:-./results}
IMG_W=${IMG_W:-imagenet}
FHE_PY=${FHE_PY:-python}   # a Python with concrete-ml installed (Python <= 3.12), e.g. FHE_PY=~/fhe-env/bin/python
mkdir -p "$RES" logs
BLOCKS=${*:-fix dp ts celeba}
has() { [[ " $BLOCKS " == *" $1 "* ]]; }
FAILED=()
run() { local name=$1; shift; echo "[$(date +%H:%M:%S)] $name"; "$@" 2>&1 | tee "logs/$name.log"; [[ ${PIPESTATUS[0]} -eq 0 ]] || FAILED+=("$name"); }

if has fix; then
  # T5-base: PURLOCK diverged at lr 1e-3 (two seeds at 0.5); plain and PURLOCK both re-run at lr 1e-4
  run t5 python run_utility.py --cache $CACHE/sst_t5.pt --out $RES/utility_t5.json --tag sst/t5 --rank 64 --lr 1e-4 --epochs 30
  # component ablation with dropout 0.5 (does "w/o dual-level" still beat "full"?)
  run ablation_do5 python run_ablation.py --cache $CACHE/c10_r18.pt --out $RES/ablation_do5.json --tag cifar10/resnet18_do5 --dropout 0.5
fi

if has dp; then
  # DP-Adam on SVHN and SST (CIFAR-10 and IMDb are done); new file so the finished runs are not touched
  run dp_svhn python run_dp.py --cache $CACHE/svhn_r18.pt --out $RES/dp_svhn_sst.json --tag dp/svhn/resnet18
  run dp_sst  python run_dp.py --cache $CACHE/sst_bert.pt --out $RES/dp_svhn_sst.json --tag dp/sst/bert --rank 64
fi

if has ts; then
  # stock prediction, re-run with the current construction: non-protection, PURLOCK, DP-Adam (eps 1), 5 seeds.
  # Both targets are run (a few seconds each); "return" predicts the log return, "level" the scaled price.
  # Needs yfinance, or TS_CSV=/path/to/AAPL.csv with a Close column.
  for arch in lstm rnn; do
    for tgt in return level; do
      run ts_${arch}_${tgt} python run_timeseries.py --arch $arch --target $tgt --out $RES/timeseries_ret.json ${TS_CSV:+--csv $TS_CSV}
    done
  done
  run ts_figs python make_ts_figs.py --results $RES/timeseries_ret.json --out figs_ts
  run ts_figs_level python make_ts_figs.py --results $RES/timeseries_ret.json --suffix _level --out figs_ts_level
fi

if has fhe; then
  # FHE baseline re-measured: accuracy on the full test split (Concrete ML simulation = same circuit as FHE),
  # 20 images with real encryption for timing.  CPU only; the encrypted part can take an hour or more per data set.
  run fhe_cifar10 $FHE_PY run_fhe.py --dataset cifar10 --data "$DATA" --out $RES/fhe.json
  run fhe_svhn    $FHE_PY run_fhe.py --dataset svhn    --data "$DATA" --out $RES/fhe.json
fi

if has celeba; then
  # CelebA identity/attribute CKA (needs CelebA under $DATA; torchvision downloads it if it can)
  [[ -f "$CACHE/celeba_r18.pt" ]] || run celeba_feat python features.py --data "$DATA" --out "$CACHE/celeba_r18.pt" \
      --dataset celeba --model resnet18 --weights $IMG_W --fe layer1 --fi layer2
  run celeba_cka python run_attacks.py --cache $CACHE/celeba_r18.pt --out $RES/attacks_celeba.json --tag celeba --attacks cka
fi

python make_tables.py --results $RES --out $RES/summary.md
echo
echo "new files: $RES/utility_t5.json $RES/ablation_do5.json $RES/dp_svhn_sst.json $RES/timeseries_ret.json $RES/fhe.json $RES/attacks_celeba.json figs_ts/*.pdf"
if ((${#FAILED[@]})); then echo "FAILED: ${FAILED[*]} (send me logs/<name>.log)"; else echo "all blocks finished"; fi
