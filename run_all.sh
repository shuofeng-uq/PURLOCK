#!/usr/bin/env bash
# Runs every experiment of the paper, in priority order, then writes results/summary.md.
#   bash run_all.sh            # everything
#   bash run_all.sh p0         # only the must-have block (Table I, security, efficiency)
#   bash run_all.sh p1 p2      # later blocks
# Re-running is safe: caches are reused, and finished runs are overwritten seed by seed.
set -euo pipefail
cd "$(dirname "$0")"
DATA=${DATA:-./data}          # torchvision data root (CIFAR-10/100, SVHN, CelebA)
CACHE=${CACHE:-./cache}       # feature caches (CIFAR-10 ResNet-18 ~2 GB each)
RES=${RES:-./results}
IMG_W=${IMG_W:-imagenet}      # image extractor weights: imagenet | public (pre-train on CIFAR-100) | random
mkdir -p "$CACHE" "$RES" logs
BLOCKS=${*:-p0 p1 p2}
has() { [[ " $BLOCKS " == *" $1 "* ]]; }
feat() { local out=$1; shift; [[ -f "$CACHE/$out" ]] || python features.py --data "$DATA" --out "$CACHE/$out" "$@"; }
log() { echo "[$(date +%H:%M:%S)] $*"; }

if has p0; then
  log "P0: feature caches"
  feat c10_r18.pt  --dataset cifar10 --model resnet18 --weights $IMG_W --fe layer1 --fi layer2 --public cifar100 --keep-images
  feat svhn_r18.pt --dataset svhn    --model resnet18 --weights $IMG_W --fe layer1 --fi layer2 --keep-images
  feat sst_bert.pt  --dataset sst  --model bert --fe 1 --fi 12 --public auto
  feat imdb_bert.pt --dataset imdb --model bert --fe 1 --fi 12 --public auto

  log "P0: Table I + efficiency (5 seeds)"
  python run_utility.py --cache $CACHE/c10_r18.pt  --out $RES/utility.json --tag cifar10/resnet18 --check-equivalence
  python run_utility.py --cache $CACHE/svhn_r18.pt --out $RES/utility.json --tag svhn/resnet18
  python run_utility.py --cache $CACHE/sst_bert.pt  --out $RES/utility.json --tag sst/bert  --rank 64
  python run_utility.py --cache $CACHE/imdb_bert.pt --out $RES/utility.json --tag imdb/bert --rank 64

  log "P0: security table (CIFAR-10 with label budget; SVHN, SST for Supplementary E)"
  python run_security.py --cache $CACHE/c10_r18.pt  --out $RES/security.json --tag cifar10 --budgets 20 100 500 2000 10000 50000
  python run_security.py --cache $CACHE/svhn_r18.pt --out $RES/security.json --tag svhn
  python run_security.py --cache $CACHE/sst_bert.pt --out $RES/security.json --tag sst --rank 64 --kpa 256 512 768
fi

if has p1; then
  log "P1: ablations"
  python run_ablation.py --cache $CACHE/c10_r18.pt --out $RES/ablation.json --tag cifar10/resnet18
  feat c10_r18_fi3.pt --dataset cifar10 --model resnet18 --weights $IMG_W --fe layer1 --fi layer3
  feat c10_r18_fi4.pt --dataset cifar10 --model resnet18 --weights $IMG_W --fe layer1 --fi layer4
  feat sst_bert_fi11.pt --dataset sst --model bert --fe 1 --fi 11
  feat sst_bert_fi10.pt --dataset sst --model bert --fe 1 --fi 10
  python run_utility.py --cache $CACHE/c10_r18_fi3.pt --out $RES/utility.json --tag cifar10/resnet18_fi3 --skip-plain
  python run_utility.py --cache $CACHE/c10_r18_fi4.pt --out $RES/utility.json --tag cifar10/resnet18_fi4 --skip-plain
  python run_utility.py --cache $CACHE/sst_bert_fi11.pt --out $RES/utility.json --tag sst/bert_fi11 --rank 64 --skip-plain
  python run_utility.py --cache $CACHE/sst_bert_fi10.pt --out $RES/utility.json --tag sst/bert_fi10 --rank 64 --skip-plain
  for r in 16 64;  do python run_utility.py --cache $CACHE/c10_r18.pt --out $RES/utility.json --tag cifar10/resnet18 --rank $r --skip-plain; done
  for r in 32 128; do python run_utility.py --cache $CACHE/sst_bert.pt --out $RES/utility.json --tag sst/bert --rank $r --skip-plain; done

  log "P1: scalability (TinyCNN, DistilBERT, T5-base; ResNet-18 comes from P0)"
  feat c10_tiny.pt --dataset cifar10 --model tinycnn --weights ${TINY_W:-random}
  feat sst_distilbert.pt --dataset sst --model distilbert --fe 1 --fi 6
  feat sst_t5.pt --dataset sst --model t5 --fe 1 --fi 12
  python run_utility.py --cache $CACHE/c10_tiny.pt --out $RES/utility.json --tag cifar10/tinycnn
  python run_utility.py --cache $CACHE/sst_distilbert.pt --out $RES/utility.json --tag sst/distilbert --rank 64
  python run_utility.py --cache $CACHE/sst_t5.pt --out $RES/utility.json --tag sst/t5 --rank 64
fi

if has p2; then
  log "P2: reconstruction, SSL and task-relatedness attacks"
  python run_attacks.py --cache $CACHE/c10_r18.pt --out $RES/attacks.json --tag cifar10 --attacks align inversion ssl cka
  feat c100_r18.pt --dataset cifar100 --model resnet18 --weights $IMG_W --fe layer1 --fi layer2
  python run_attacks.py --cache $CACHE/c100_r18.pt --out $RES/attacks.json --tag cifar100 --attacks cka
  if [[ -z "${SKIP_CELEBA:-}" ]]; then
    feat celeba_r18.pt --dataset celeba --model resnet18 --weights $IMG_W --fe layer1 --fi layer2
    python run_attacks.py --cache $CACHE/celeba_r18.pt --out $RES/attacks.json --tag celeba --attacks cka
  fi
  python run_attacks.py --cache $CACHE/sst_bert.pt --out $RES/attacks.json --tag sst --attacks align ssl --rank 64

  log "P2: DP comparison with membership inference (Supplementary F)"
  python run_dp.py --cache $CACHE/c10_r18.pt  --out $RES/dp.json --tag dp/cifar10/resnet18
  python run_dp.py --cache $CACHE/imdb_bert.pt --out $RES/dp.json --tag dp/imdb/bert --rank 64
  python run_dp.py --cache $CACHE/svhn_r18.pt --out $RES/dp.json --tag dp/svhn/resnet18
  python run_dp.py --cache $CACHE/sst_bert.pt  --out $RES/dp.json --tag dp/sst/bert --rank 64

  log "P2: WSIL table"
  python run_wsil.py --cache $CACHE/c10_r18.pt  --out $RES/wsil.json --tag cifar10/resnet18 --dp-eps 1
  python run_wsil.py --cache $CACHE/svhn_r18.pt --out $RES/wsil.json --tag svhn/resnet18 --dp-eps 1

  log "P2: MarianMT on obfuscated embeddings"
  python run_marianmt.py --dataset sst  --out $RES/marianmt.json --tag sst --scale
  python run_marianmt.py --dataset imdb --out $RES/marianmt.json --tag imdb --scale

  log "P2: stock price prediction (needs yfinance or --csv)"
  python run_timeseries.py --arch lstm --out $RES/timeseries.json ${TS_CSV:+--csv $TS_CSV}
  python run_timeseries.py --arch rnn  --out $RES/timeseries.json ${TS_CSV:+--csv $TS_CSV}
fi

python make_tables.py --results $RES --out $RES/summary.md
log "done; see $RES/summary.md"
