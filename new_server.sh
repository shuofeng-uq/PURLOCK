#!/usr/bin/env bash
# One-shot setup + run on a fresh GPU server (projection-decoder attack).
#   bash new_server.sh                      # venv + pip, download CIFAR-10/100 + ImageNet ResNet-18, build the
#                                           # feature cache, run rerun3.sh
#   DATA=/data/torchvision bash new_server.sh   # reuse an existing torchvision data root
#   SKIP_ENV=1 bash new_server.sh           # torch/torchvision/scipy already installed in the current env
#   EXTRA="--data-on-cpu" bash new_server.sh    # low GPU memory
#   DOWNLOAD_ONLY=1 bash new_server.sh     # env + data/weights download only (cluster login node), no GPU work
# Everything is idempotent: an existing venv, data set or cache is reused; re-running resumes seed by seed.
set -euo pipefail
cd "$(dirname "$0")"
DATA=${DATA:-./data}; CACHE=${CACHE:-./cache}; RES=${RES:-./results}
mkdir -p "$DATA" "$CACHE" "$RES" logs

# 1. environment ------------------------------------------------------------------------------------------
if [[ -z "${SKIP_ENV:-}" ]]; then
  PY=$(command -v python3 || command -v python)
  if ! "$PY" -c "import torch, torchvision, scipy, PIL" 2>/dev/null; then
    [[ -d venv ]] || "$PY" -m venv venv
    # shellcheck disable=SC1091
    source venv/bin/activate
    pip install -U pip >/dev/null
    pip install -r requirements.txt
  fi
fi
python - <<'PY'
import torch, torchvision, scipy, PIL
print(f"torch {torch.__version__}  torchvision {torchvision.__version__}  cuda {torch.cuda.is_available()}",
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "(NO GPU: the run will be slow)")
PY

# 1b. optional: only fetch the data sets and the ImageNet weights (e.g. on a cluster login node that has
#     internet access), then exit; the GPU job later runs with SKIP_ENV=1 ---------------------------------
if [[ -n "${DOWNLOAD_ONLY:-}" ]]; then
  python - "$DATA" <<'PY'
import sys, torchvision
from torchvision.models import resnet18, ResNet18_Weights
root = sys.argv[1]
torchvision.datasets.CIFAR10(root, train=True, download=True); torchvision.datasets.CIFAR100(root, train=True, download=True)
resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
print("downloaded CIFAR-10/100 to", root, "and resnet18-f37072fd.pth to the torch hub cache")
PY
  exit 0
fi

# 2. feature cache: the same command as run_all.sh p0 (CIFAR-10 owner data, ImageNet ResNet-18 frozen,
#    f_e = layer1, f_i = layer2, 20k public CIFAR-100 images + the test images kept for the decoder) ------
if [[ ! -f "$CACHE/c10_r18.pt" ]]; then
  echo "[$(date +%H:%M:%S)] building $CACHE/c10_r18.pt (downloads CIFAR-10/100 ~340 MB and ResNet-18 weights 45 MB)"
  python features.py --data "$DATA" --out "$CACHE/c10_r18.pt" --dataset cifar10 --model resnet18 --weights imagenet \
      --fe layer1 --fi layer2 --public cifar100 --keep-images 2>&1 | tee logs/features_c10.log
fi

# 3. the attack --------------------------------------------------------------------------------------------
CACHE=$CACHE RES=$RES EXTRA=${EXTRA:-} bash rerun3.sh
echo "DONE. Send back: $RES/projection_attack.json  $RES/projection_summary.txt  $RES/projection_examples_cifar10_seed*.png"
