"""Generalization: time-series regression (stock price prediction), PURLOCK vs. non-protection, five seeds,
test split (paper Section "Generalization", Figs. rnn/lstm NMSE and time).

    python run_timeseries.py --arch lstm --out results/timeseries.json            # AAPL via yfinance
    python run_timeseries.py --arch rnn  --out results/timeseries.json
    python run_timeseries.py --arch lstm --csv aapl.csv --out results/timeseries.json   # offline, needs a Close column

Data: daily Close of --ticker in [--start, --end), MinMax scaling (--scaler-fit: on all days for --target level;
on the train days for --target return, where it does not affect the
forecast), windows of --window days predicting the next day, chronological 80/20 split (a window belongs to the split
of its target day; the first test windows look back into the last training days).

--target (default "return"):
  return : input window = log(p_{t-k} / p_{t-1}) (scale-free), target = log(p_t / p_{t-1}) standardized on the
           train split; the price forecast is p_{t-1} exp(prediction).  This is the standard set-up: with level
           inputs, the test prices lie above the MinMax range of the train days, and a model of the level must
           extrapolate (with --target level both models lost to persistence by a factor of 30-50 in NMSE).
  level  : input = MinMax-scaled prices, target = next MinMax-scaled price.
NMSE / RMSE are always computed on the MinMax-scaled next-day price, so both targets and the persistence forecast
(tomorrow = today, logged as naive_nmse) are on the same scale; nmse_vs_naive = nmse / naive_nmse (< 1: better
than persistence).

N_f: a frozen, randomly initialized stacked LSTM/RNN (hidden 64, fixed --extractor-seed), built from single-layer
modules so that every layer's output is accessible.  f_e = first layer's output at the last time step,
f_i = last layer's output at the last time step (both 64-d).  Features are extracted once and shared by all seeds.

"Non-protection" trains N_t = TaskModule(64, 64, 1) with MSE on (f_e, f_i); PURLOCK trains the purified copy of
the same initialization on (f~_e, f~_i), one Key per data set (sigma fitted on the train split, the same key
obfuscates the test split).  Each seed changes the key, the initialization and the data order.

Metrics (test split): NMSE = MSE / Var(y_test) in the scaled space, RMSE in price units (inverse MinMax), and
mse_price = RMSE^2, the MSE in price units shown in the paper's figures; make_ts_figs.py plots mse_price.
Timings (seconds): extract_s (N_f forward, shared), keygen_s, obfuscate_s, purify_s, pt_s = keygen+obfuscate+purify,
et_s = train_s, tt_s = pt_s + et_s.

DP baseline (--dp-eps, default 1; pass --dp-eps with no value to skip): the same initialization of N_t trained on the
plaintext features with run_dp.train_dp (Opacus DP-Adam, Poisson sampling, clipping at --max-grad-norm, RDP
accountant at --delta), same epochs / lr / batch size, MSE loss; logged as "<name>/dpsgd_eps<e>".
"""
import argparse, sys
import numpy as np
import torch
import torch.nn as nn

from lib import (DEV, Key, TaskModule, Results, groups_for, logits_of, purify, timed, train)


# ---------------------------------------------------------------- data
def load_close(a):
    if a.csv:
        import pandas as pd
        df = pd.read_csv(a.csv)
        col = next((c for c in df.columns if str(c).strip().lower() == "close"), None)
        if col is None:
            sys.exit(f"--csv {a.csv}: no 'Close' column (columns: {list(df.columns)})")
        date = next((c for c in df.columns if str(c).strip().lower() in ("date", "datetime")), None)
        if date is not None:
            df[date] = pd.to_datetime(df[date])
            df = df.sort_values(date)
            df = df[(df[date] >= a.start) & (df[date] < a.end)] if not a.no_date_filter else df
        close = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(np.float64)
        src = f"csv:{a.csv}"
    else:
        try:
            import yfinance as yf
        except ImportError:
            sys.exit("yfinance is not installed: run `pip install yfinance`, or pass --csv <file with a Close column>")
        df = yf.download(a.ticker, start=a.start, end=a.end, progress=False, auto_adjust=False)
        if df is None or len(df) == 0:
            sys.exit(f"yfinance returned no data for {a.ticker} [{a.start}, {a.end}); use --csv for offline data")
        close = df["Close"].to_numpy(np.float64).reshape(-1)   # newer yfinance returns a (n, 1) frame
        close = close[np.isfinite(close)]
        src = f"yfinance:{a.ticker}"
    return close, src


def make_windows(close, window, train_frac, target="return", scaler_fit="train"):
    """Windows (n, window, 1), training targets (n,), and what evaluation needs, split chronologically by the
    target day.  `ev` = (scaled price of day t-1, scaled price of day t, target mean, target std) per split."""
    n_tr_days = int(len(close) * train_frac)
    fit = close if scaler_fit == "all" else close[:n_tr_days]
    lo, hi = fit.min(), fit.max()
    s = (close - lo) / (hi - lo)
    idx = np.arange(window, len(s))                              # target day t, input days t-window .. t-1
    tr = idx < n_tr_days
    last, nxt = s[idx - 1], s[idx]
    if target == "level":
        X = np.stack([s[t - window:t] for t in idx])
        y = s[idx]
        mu, sd = 0.0, 1.0
    else:
        lp = np.log(close)
        X = np.stack([lp[t - window:t] - lp[t - 1] for t in idx])
        r = lp[idx] - lp[idx - 1]
        mu, sd = r[tr].mean(), r[tr].std()
        y = (r - mu) / sd
    X = torch.from_numpy(X[:, :, None].astype(np.float32))
    y = torch.from_numpy(y.astype(np.float32))
    ev = lambda m: (torch.from_numpy(last[m].astype(np.float32)), torch.from_numpy(nxt[m].astype(np.float32)),
                    float(mu), float(sd))
    return X[tr], y[tr], X[~tr], y[~tr], ev(tr), ev(~tr), (float(lo), float(hi)), n_tr_days


# ---------------------------------------------------------------- frozen extractor N_f
class StackedRecurrent(nn.Module):
    """Stack of single-layer nn.LSTM / nn.RNN modules; returns every layer's output at the last time step."""

    def __init__(self, arch, layers, hidden=64, d_in=1):
        super().__init__()
        cell = nn.LSTM if arch == "lstm" else nn.RNN
        self.layers = nn.ModuleList([cell(d_in if k == 0 else hidden, hidden, batch_first=True) for k in range(layers)])

    def forward(self, x):
        outs = []
        for layer in self.layers:
            x, _ = layer(x)
            outs.append(x[:, -1])
        return outs


@torch.no_grad()
def extract(nf, X, bs=4096):
    fe, fi = [], []
    for k in range(0, X.size(0), bs):
        outs = nf(X[k:k + bs].to(DEV))
        fe.append(outs[0])
        fi.append(outs[-1])
    return torch.cat(fe), torch.cat(fi)


# ---------------------------------------------------------------- metrics
def to_price(out, ev, target, lohi):
    """Model output -> MinMax-scaled next-day price."""
    if target == "level":
        return out
    last, _, mu, sd = ev
    lo, hi = lohi
    p_last = last.to(DEV) * (hi - lo) + lo
    return (p_last * torch.exp(out * sd + mu) - lo) / (hi - lo)


@torch.no_grad()
def evaluate_reg(model, fe, fi, ev, target, lohi, naive_nmse):
    p = to_price(logits_of(model, fe, fi).squeeze(-1), ev, target, lohi)
    y = ev[1].to(DEV)
    mse = ((p - y) ** 2).mean().item()
    lo, hi = lohi
    rmse = (((p - y) * (hi - lo)) ** 2).mean().sqrt().item()     # inverse MinMax: price = s (hi - lo) + lo
    nmse = mse / y.var(unbiased=False).item()
    return dict(nmse=nmse, mse=mse, rmse=rmse, mse_price=rmse ** 2, nmse_vs_naive=nmse / naive_nmse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="results JSON (appended)")
    ap.add_argument("--tag", default="aapl", help="name prefix in the results file")
    ap.add_argument("--arch", default="lstm", choices=["lstm", "rnn"])
    ap.add_argument("--layers", type=int, default=None, help="recurrent layers (default: 4 for LSTM, 5 for RNN)")
    ap.add_argument("--extractor-seed", type=int, default=0, help="seed of the frozen random N_f")
    ap.add_argument("--ticker", default="AAPL")
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--end", default="2022-01-01")
    ap.add_argument("--csv", default=None, help="offline data: CSV with a Close column (and optionally Date)")
    ap.add_argument("--no-date-filter", action="store_true", help="use all rows of --csv, ignoring --start/--end")
    ap.add_argument("--window", type=int, default=20)
    ap.add_argument("--target", default="return", choices=["return", "level"], help="see the module docstring")
    ap.add_argument("--scaler-fit", default=None, choices=["all", "train"],
                    help="days the MinMax scaling is fitted on (default: all for level, train for return)")
    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--opt", default="adam", choices=["adam", "sgd"])
    ap.add_argument("--rank", type=int, default=32, help="low rank of the purified layers (capped at 64)")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--groups", type=int, default=64, help="number of reweighting groups (64 = per dimension)")
    ap.add_argument("--dp-eps", type=float, nargs="*", default=[1.0], help="DP-Adam baseline rows (empty: skip)")
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    a = ap.parse_args()
    layers = a.layers or (4 if a.arch == "lstm" else 5)
    rank = min(a.rank, 64)

    close, src = load_close(a)
    X_tr, y_tr, X_te, y_te, ev_tr, ev_te, lohi, n_tr_days = make_windows(close, a.window, a.train_frac, a.target,
                                                                         a.scaler_fit or ("all" if a.target == "level" else "train"))
    y_tr, y_te = y_tr.to(DEV), y_te.to(DEV)                     # float, shape (n,), as lib.train(loss="mse") expects

    torch.manual_seed(a.extractor_seed)
    nf = StackedRecurrent(a.arch, layers).to(DEV).eval()
    for p_ in nf.parameters():
        p_.requires_grad_(False)
    ext = {}
    with timed(ext, "extract_s"):
        fe_tr, fi_tr = extract(nf, X_tr)
        fe_te, fi_te = extract(nf, X_te)
    d_e, d_i = fe_tr.size(1), fi_tr.size(1)
    groups = groups_for(d_e, a.groups)

    # reference: persistence forecast (tomorrow = today), in the same scaled space
    naive, y_lvl = ev_te[0].to(DEV), ev_te[1].to(DEV)
    naive_nmse = (((naive - y_lvl) ** 2).mean() / y_lvl.var(unbiased=False)).item()
    naive_rmse = ((((naive - y_lvl) * (lohi[1] - lohi[0])) ** 2).mean().sqrt()).item()

    name = f"{a.tag}/{a.arch}" + ("_level" if a.target == "level" else "")
    R = Results(a.out)
    R.R["config"][name] = dict(source=src, days=len(close), train_days=n_tr_days, window=a.window, target=a.target,
                               layers=layers,
                               hidden=64, extractor_seed=a.extractor_seed, rank=rank, task_hidden=a.hidden,
                               groups=groups, epochs=a.epochs, lr=a.lr, bs=a.bs, opt=a.opt,
                               train=len(y_tr), test=len(y_te), price_min=lohi[0], price_max=lohi[1],
                               extract_s=ext["extract_s"], naive_nmse=naive_nmse, naive_rmse=naive_rmse)
    kw = dict(epochs=a.epochs, lr=a.lr, bs=a.bs, opt=a.opt, loss="mse")
    print(f"{name}: {src} days={len(close)} layers={layers} d_e={d_e} d_i={d_i} train={len(y_tr)} test={len(y_te)} "
          f"rank={rank} groups={groups} device={DEV} extract={ext['extract_s']:.3f}s "
          f"| persistence NMSE={naive_nmse:.4f} RMSE={naive_rmse:.3f}", flush=True)

    for seed in a.seeds:
        torch.manual_seed(seed)
        m0 = TaskModule(d_e, d_i, 1, rank, a.hidden).to(DEV)
        init = {k: v.clone() for k, v in m0.state_dict().items()}

        t = {"extract_s": ext["extract_s"]}
        with timed(t, "train_s"):
            train(m0, fe_tr, fi_tr, y_tr, seed=seed, **kw)
        t.update(pt_s=0.0, et_s=t["train_s"], tt_s=t["train_s"])
        R.log(f"{name}/plain", seed, {**evaluate_reg(m0, fe_te, fi_te, ev_te, a.target, lohi, naive_nmse), **t})

        t = {"extract_s": ext["extract_s"]}
        with timed(t, "keygen_s"):
            key = Key(d_e, d_i, groups, seed=10_000 + seed)
        with timed(t, "obfuscate_s"):
            oe_tr, oi_tr = key.obfuscate(fe_tr, fi_tr)   # sigma fitted on the training split
            oe_te, oi_te = key.obfuscate(fe_te, fi_te)
        m1 = TaskModule(d_e, d_i, 1, rank, a.hidden).to(DEV)
        m1.load_state_dict(init)
        with timed(t, "purify_s"):
            p = purify(m1, key)
        with timed(t, "train_s"):
            train(p, oe_tr, oi_tr, y_tr, seed=seed, **kw)
        pt = t["keygen_s"] + t["obfuscate_s"] + t["purify_s"]
        t.update(pt_s=pt, et_s=t["train_s"], tt_s=pt + t["train_s"])
        R.log(f"{name}/purlock", seed, {**evaluate_reg(p, oe_te, oi_te, ev_te, a.target, lohi, naive_nmse), **t})
        del oe_tr, oi_tr, oe_te, oi_te, key

        for eps in a.dp_eps:
            from run_dp import train_dp
            m2 = TaskModule(d_e, d_i, 1, rank, a.hidden).to(DEV)
            m2.load_state_dict(init)
            t = {"extract_s": ext["extract_s"]}
            with timed(t, "train_s"):
                m2, info = train_dp(m2, fe_tr, fi_tr, y_tr, eps, a.delta, a.max_grad_norm, a.epochs, a.lr, a.bs,
                                    a.opt, seed, loss="mse")
            t.update(pt_s=0.0, et_s=t["train_s"], tt_s=t["train_s"])
            R.log(f"{name}/dpsgd_eps{eps:g}", seed,
                  {**evaluate_reg(m2, fe_te, fi_te, ev_te, a.target, lohi, naive_nmse), **t, **info})
        if DEV.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
