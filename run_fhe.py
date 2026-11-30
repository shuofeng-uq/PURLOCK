"""FHE baseline of Tables I and II (Concrete ML).

    python run_fhe.py --dataset cifar10 --out results/fhe.json
    python run_fhe.py --dataset svhn    --out results/fhe.json

Model and training: SimpleCNN (conv 3->6, max-pool, fc 1536->64->10), trained on
plaintext images for 5 epochs with Adam (lr 1e-3, batch 64, MSE on one-hot targets), then compiled with Concrete ML
(compile_torch_model, n_bits=3).  Encrypted training is infeasible at this scale, so the model is trained on
plaintext and only inference is encrypted, as stated in Supplementary C.

Logged per seed (under "<dataset>/fhe"):
  acc_plain / f1_plain : float model, full test split
  acc / f1             : Concrete ML simulation (fhe="simulate") on the full test split; simulation runs the same
                         quantized circuit as encrypted execution, so its predictions are those of FHE inference
  exec_n, exec_agree   : number of test images run with real encryption (fhe="execute") and the fraction whose
                         prediction equals the simulated one (should be 1.0)
  train_s, compile_s, keygen_s, enc_infer_s (mean seconds per encrypted image)
  enc_train_lb_s       : lower bound for training under encryption = enc_infer_s x #train x epochs (one encrypted
                         forward pass per sample and epoch, backward pass not counted).  This is the quantity to report
                         as ET of FHE in Table II, labelled as an estimate.
Needs concrete-ml (pip install concrete-ml) and runs on CPU.
"""
import argparse, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor

from lib import Results


class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 6, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(6 * 16 * 16, 64)
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv(x)))
        x = x.flatten(1)
        return self.fc2(F.relu(self.fc1(x)))


def load(name, root):
    if name == "cifar10":
        tr = datasets.CIFAR10(root, train=True, download=True, transform=ToTensor())
        te = datasets.CIFAR10(root, train=False, download=True, transform=ToTensor())
    else:
        tr = datasets.SVHN(root, split="train", download=True, transform=ToTensor())
        te = datasets.SVHN(root, split="test", download=True, transform=ToTensor())
    return tr, te


def stack(ds):
    x, y = zip(*[ds[i] for i in range(len(ds))])
    return torch.stack(x), torch.tensor(y)


def macro_f1(pred, y, C=10):
    f = []
    for c in range(C):
        tp = ((pred == c) & (y == c)).sum()
        p, r = tp / max((pred == c).sum(), 1), tp / max((y == c).sum(), 1)
        f.append(0.0 if p + r == 0 else 2 * p * r / (p + r))
    return float(np.mean(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cifar10", choices=["cifar10", "svhn"])
    ap.add_argument("--data", default="./data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--n-bits", type=int, default=3)
    ap.add_argument("--rounding-bits", type=int, default=6,
                    help="Concrete ML rounding_threshold_bits (without it, 3-bit compilation finds no FHE parameters "
                         "for fc1; 0 disables)")
    ap.add_argument("--calib", type=int, default=1000, help="training images used to calibrate quantization")
    ap.add_argument("--n-exec", type=int, default=20, help="test images run with real encryption")
    a = ap.parse_args()
    from concrete.ml.torch.compile import compile_torch_model

    tr, te = load(a.dataset, a.data)
    x_te, y_te = stack(te)
    R = Results(a.out)
    for seed in a.seeds:
        torch.manual_seed(seed)
        model = SimpleCNN()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        loader = DataLoader(tr, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(seed))
        t0 = time.perf_counter()
        model.train()
        for _ in range(a.epochs):
            for x, y in loader:
                loss = F.mse_loss(model(x), F.one_hot(y, 10).float())
                opt.zero_grad()
                loss.backward()
                opt.step()
        train_s = time.perf_counter() - t0
        model.eval()
        with torch.no_grad():
            pred_plain = torch.cat([model(x_te[k:k + 1000]).argmax(1) for k in range(0, len(x_te), 1000)])

        calib = torch.stack([tr[i][0] for i in torch.randperm(len(tr), generator=torch.Generator().manual_seed(seed))[:a.calib]])
        kw = dict(n_bits=a.n_bits)
        if a.rounding_bits:
            kw["rounding_threshold_bits"] = a.rounding_bits
        t0 = time.perf_counter()
        qm = compile_torch_model(model, calib, **kw)
        compile_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        qm.fhe_circuit.keygen()
        keygen_s = time.perf_counter() - t0

        xs = x_te.numpy()
        sim = np.concatenate([qm.forward(xs[k:k + 500], fhe="simulate").argmax(1) for k in range(0, len(xs), 500)])
        enc_t, agree = [], 0
        for i in range(a.n_exec):
            t0 = time.perf_counter()
            out = qm.forward(xs[i:i + 1], fhe="execute")
            enc_t.append(time.perf_counter() - t0)
            agree += int(out.argmax(1)[0] == sim[i])
        enc = float(np.mean(enc_t)) if enc_t else float("nan")     # --n-exec 0: simulation only
        y_np, sim_t = y_te.numpy(), torch.from_numpy(sim)
        R.log(f"{a.dataset}/fhe", seed, dict(
            acc=float((sim == y_np).mean()), f1=macro_f1(sim_t, y_te),
            acc_plain=float((pred_plain == y_te).float().mean()), f1_plain=macro_f1(pred_plain, y_te),
            exec_n=a.n_exec, exec_agree=agree / max(a.n_exec, 1), n_bits=a.n_bits, train_s=train_s, compile_s=compile_s,
            keygen_s=keygen_s, enc_infer_s=enc, enc_train_lb_s=enc * len(tr) * a.epochs))


if __name__ == "__main__":
    main()
