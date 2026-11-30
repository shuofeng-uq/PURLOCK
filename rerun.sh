#!/usr/bin/env bash
# Additional runs on top of run_all.sh (T5-base, dropout ablation, DP, label budget, time series).
# Uses the caches that run_all.sh already built (same DATA / CACHE / RES as before).
#   bash rerun.sh            # everything below, in this order
#   bash rerun.sh fix        # only T5 + dropout ablation (a few minutes)
#   bash rerun.sh dp p2      # later blocks
set -euo pipefail
cd "$(dirname "$0")"
DATA=${DATA:-./data}
CACHE=${CACHE:-./cache}
RES=${RES:-./results}
IMG_W=${IMG_W:-imagenet}
mkdir -p "$RES" logs
BLOCKS=${*:-fix dp p2}
has() { [[ " $BLOCKS " == *" $1 "* ]]; }
feat() { local out=$1; shift; [[ -f "$CACHE/$out" ]] || python features.py --data "$DATA" --out "$CACHE/$out" "$@"; }
log() { echo "[$(date +%H:%M:%S)] $*"; }

if has fix; then
  log "fix 1/2: T5-base with a smaller learning rate (PURLOCK diverged at lr 1e-3); plain and PURLOCK both re-run"
  python run_utility.py --cache $CACHE/sst_t5.pt --out $RES/utility_t5.json --tag sst/t5 --rank 64 --lr 1e-4 --epochs 30

  log "fix 2/2: component ablation with dropout 0.5 (checks whether w/o dual-level still beats full)"
  python run_ablation.py --cache $CACHE/c10_r18.pt --out $RES/ablation_do5.json --tag cifar10/resnet18_do5 --dropout 0.5
fi

if has dp; then
  log "dp: DP-Adam on the same frozen pipeline, eps 1/3/8, all four data sets (Table I/II row + Supplementary F)"
  python run_dp.py --cache $CACHE/c10_r18.pt   --out $RES/dp.json --tag dp/cifar10/resnet18
  python run_dp.py --cache $CACHE/svhn_r18.pt  --out $RES/dp.json --tag dp/svhn/resnet18
  python run_dp.py --cache $CACHE/sst_bert.pt  --out $RES/dp.json --tag dp/sst/bert --rank 64
  python run_dp.py --cache $CACHE/imdb_bert.pt --out $RES/dp.json --tag dp/imdb/bert --rank 64
fi

if has p2; then
  # CIFAR-10 attacks and CIFAR-100 CKA are already in attacks.json; only the missing parts of P2 are here.
  if [[ -z "${SKIP_CELEBA:-}" ]]; then
    log "p2: CelebA identity/attribute CKA"
    feat celeba_r18.pt --dataset celeba --model resnet18 --weights $IMG_W --fe layer1 --fi layer2
    python run_attacks.py --cache $CACHE/celeba_r18.pt --out $RES/attacks.json --tag celeba --attacks cka
  fi
  log "p2: SST alignment + SSL"
  python run_attacks.py --cache $CACHE/sst_bert.pt --out $RES/attacks.json --tag sst --attacks align ssl --rank 64

  log "p2: WSIL table"
  python run_wsil.py --cache $CACHE/c10_r18.pt  --out $RES/wsil.json --tag cifar10/resnet18 --dp-eps 1
  python run_wsil.py --cache $CACHE/svhn_r18.pt --out $RES/wsil.json --tag svhn/resnet18 --dp-eps 1

  log "p2: MarianMT on obfuscated embeddings"
  python run_marianmt.py --dataset sst  --out $RES/marianmt.json --tag sst --scale
  python run_marianmt.py --dataset imdb --out $RES/marianmt.json --tag imdb --scale

  log "p2: stock price prediction (needs yfinance, or TS_CSV=/path/to/AAPL.csv)"
  python run_timeseries.py --arch lstm --out $RES/timeseries.json ${TS_CSV:+--csv $TS_CSV}
  python run_timeseries.py --arch rnn  --out $RES/timeseries.json ${TS_CSV:+--csv $TS_CSV}
fi

python make_tables.py --results $RES --out $RES/summary.md
log "done; send me the new files in $RES (utility_t5.json, ablation_do5.json, dp.json, attacks.json, wsil.json, marianmt.json, timeseries.json)"
