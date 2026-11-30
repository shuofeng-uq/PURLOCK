"""Can a public pre-trained seq2seq model use PURLOCK-obfuscated token embeddings without the key?
(MarianMT en->de: misuse of a public generative model.)

    python run_marianmt.py --dataset sst  --out results/marianmt.json --tag sst
    python run_marianmt.py --dataset imdb --out results/marianmt.json --tag imdb --beams 4
    python run_marianmt.py --selftest      # tiny random MarianMTModel, no downloads

The encoder input of Marian is E = embed_tokens(ids) * embed_scale (sqrt(d_model) when scale_embedding);
positional embeddings are added inside the encoder.  Passing `inputs_embeds` skips the scaling, so we pass the
scaled E ourselves and assert that this path reproduces the `input_ids` path token for token.  Rows per seed:
  plain      greedy/beam translation of the plaintext (the reference; BLEU 100 by construction)
  obfuscated E Q fed via inputs_embeds, Q a seeded Haar orthogonal key (d_model x d_model)
  obf_scaled E Q S with PURLOCK's secret per-group scale S (lib.Key, sigma fitted on the owner's tokens; --scale)
  derotated  (E Q) Q^T, sanity check: must reproduce `plain`
Metrics: sacrebleu corpus BLEU against the plaintext translations, exact-match rate, mean output length (tokens).
Rotation is done in float64 and cast back, so the de-rotated embeddings equal E to float32 rounding.
"""
import argparse, os

import torch

from lib import DEV, Key, Results, groups_for, haar_orthogonal

SCRATCH = "/tmp/claude-0/-home-claude/6d3e1636-a8a5-5a4a-b511-7193c9bddfc8/scratchpad/agent_mt"


# ---------------------------------------------------------------- embeddings / generation
def encoder_embeds(model, ids):
    """Exactly what MarianEncoder.forward computes when given input_ids (before positions are added)."""
    enc = model.get_encoder()
    return enc.embed_tokens(ids) * enc.embed_scale


def transform(E, M=None, s=None):
    """E M (and then * s), computed in float64; M: d x d, s: d."""
    X = E.double()
    if M is not None:
        X = X @ M.double()
    if s is not None:
        X = X * s.double()
    return X.to(E.dtype)


@torch.no_grad()
def generate(model, batches, a, fn=None):
    """Token-id outputs for each batch; fn=None uses input_ids, else inputs_embeds = fn(scaled E)."""
    outs = []
    max_new = min(a.max_new_tokens, model.config.max_position_embeddings - 1)  # decoder positions must fit
    kw = dict(num_beams=a.beams, do_sample=False, max_new_tokens=max_new, early_stopping=a.beams > 1)
    for ids, mask in batches:
        ids, mask = ids.to(DEV), mask.to(DEV)
        if fn is None:
            g = model.generate(input_ids=ids, attention_mask=mask, **kw)
        else:
            g = model.generate(inputs_embeds=fn(encoder_embeds(model, ids)), attention_mask=mask, **kw)
        outs += [strip(row, model.config) for row in g.tolist()]
    return outs


def strip(row, cfg):
    special = {cfg.pad_token_id, cfg.eos_token_id, cfg.decoder_start_token_id}
    return [t for t in row if t not in special]


def metrics(hyp_ids, ref_ids, decode):
    import sacrebleu
    hyps, refs = [decode(h) for h in hyp_ids], [decode(r) for r in ref_ids]
    bleu = sacrebleu.corpus_bleu(hyps, [refs])
    return dict(bleu=float(bleu.score),
                exact_match=sum(h == r for h, r in zip(hyp_ids, ref_ids)) / len(ref_ids),
                mean_len=sum(map(len, hyp_ids)) / len(hyp_ids),
                ref_mean_len=sum(map(len, ref_ids)) / len(ref_ids))


def make_scale(model, batches, Q, seed, groups):
    """PURLOCK's secret scale S = sigma * rho (lib.Key): sigma fitted on the owner's rotated, non-pad tokens."""
    d = Q.size(0)
    key = Key(d, 1, groups_for(d, groups), seed, device=DEV)
    key.Q_e = Q  # same Q as the 'obfuscated' row (Key draws Q_e first from the same seed anyway)
    toks = torch.cat([encoder_embeds(model, ids.to(DEV))[mask.to(DEV).bool()] for ids, mask in batches])
    key.obfuscate(toks, torch.zeros(toks.size(0), 1, device=DEV))
    return key.scale_vector()


# ---------------------------------------------------------------- experiment
def run(model, batches, decode, a, R, tag):
    model.to(DEV).eval()
    name = f"{tag}/marianmt"

    plain = generate(model, batches, a)
    via_embeds = generate(model, batches, a, fn=lambda E: E)
    assert via_embeds == plain, "inputs_embeds path does not reproduce the input_ids path"
    print(f"{tag}: inputs_embeds path reproduces input_ids path on all {len(plain)} inputs", flush=True)
    res = {}
    for seed in a.seeds:
        R.log(f"{name}/plain", seed, metrics(plain, plain, decode))
        Q = haar_orthogonal(model.config.d_model, torch.Generator().manual_seed(10_000 + seed), DEV, torch.float64)
        orth_err = (Q.T @ Q - torch.eye(Q.size(0), device=DEV, dtype=Q.dtype)).abs().max().item()

        obf = generate(model, batches, a, fn=lambda E: transform(E, Q))
        R.log(f"{name}/obfuscated", seed, {**metrics(obf, plain, decode), "orth_err": orth_err})

        if a.scale:
            s = make_scale(model, batches, Q.float(), 10_000 + seed, a.groups).double()
            obs = generate(model, batches, a, fn=lambda E: transform(E, Q, s))
            R.log(f"{name}/obf_scaled", seed, metrics(obs, plain, decode))

        rec_err = max((transform(transform(encoder_embeds(model, ids.to(DEV)), Q), Q.T) -
                       encoder_embeds(model, ids.to(DEV))).abs().max().item() for ids, _ in batches)
        der = generate(model, batches, a, fn=lambda E: transform(transform(E, Q), Q.T))
        m = {**metrics(der, plain, decode), "embed_max_err": rec_err}
        R.log(f"{name}/derotated", seed, m)
        if m["exact_match"] < 1.0:
            print(f"WARNING: de-rotated output differs from plaintext on {1 - m['exact_match']:.2%} of inputs", flush=True)
        res[seed] = dict(plain=plain, obf=obf, der=der)
    return res


def batchify(ids, mask, bs):
    return [(ids[k:k + bs], mask[k:k + bs]) for k in range(0, ids.size(0), bs)]


def load_texts(dataset, n):
    from datasets import load_dataset
    hf = {"sst": "rotten_tomatoes", "imdb": "imdb"}[dataset]
    return list(load_dataset(hf, split="test")["text"][:n])


def selftest(a):
    """Tiny random MarianMTModel + random token ids: checks the embedding path, Q orthogonality, de-rotation."""
    from transformers import MarianConfig, MarianMTModel
    if DEV.type == "cpu":
        torch.set_num_threads(1)  # tiny model: multi-threaded CPU kernels are slower than one thread
    torch.manual_seed(0)
    V, pad, eos = 1000, 999, 0
    cfg = MarianConfig(vocab_size=V, decoder_vocab_size=V, d_model=64, encoder_layers=2, decoder_layers=2,
                       encoder_attention_heads=4, decoder_attention_heads=4, encoder_ffn_dim=128,
                       decoder_ffn_dim=128, max_position_embeddings=256, pad_token_id=pad, eos_token_id=eos,
                       decoder_start_token_id=pad, scale_embedding=True, init_std=0.2, dropout=0.0)
    model = MarianMTModel(cfg)
    n, L = 24, 20
    ids = torch.randint(1, V - 1, (n, L))
    lens = torch.randint(5, L + 1, (n,))
    mask = (torch.arange(L)[None] < lens[:, None]).long()
    ids[torch.arange(n), lens - 1] = eos
    ids[mask == 0] = pad
    batches = batchify(ids, mask, 8)
    model.to(DEV).eval()

    # the scaling matters: unscaled embeddings must NOT reproduce input_ids (else the check above is vacuous)
    unscaled = generate(model, batches, a, fn=lambda E: E / model.get_encoder().embed_scale)
    os.makedirs(SCRATCH, exist_ok=True)
    R = Results(a.out or os.path.join(SCRATCH, "selftest.json"), config=vars(a))
    res = run(model, batches, lambda t: " ".join(map(str, t)), a, R, "selftest")
    for seed, r in res.items():
        assert r["der"] == r["plain"], f"seed {seed}: de-rotated output != plaintext output"
        assert r["obf"] != r["plain"], f"seed {seed}: obfuscation did not change any output"
    assert unscaled != res[a.seeds[0]]["plain"], "omitting embed_scale did not change outputs"
    print("SELFTEST OK: inputs_embeds == input_ids path; derotated == plain; obfuscated != plain; "
          "embed_scale is required", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Helsinki-NLP/opus-mt-en-de")
    ap.add_argument("--dataset", default="sst", choices=["sst", "imdb"])
    ap.add_argument("--n", type=int, default=500, help="first n test texts")
    ap.add_argument("--max-len", type=int, default=128, help="source truncation (tokens)")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--beams", type=int, default=1, help="1 = greedy, e.g. 4 = beam search")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--scale", action="store_true", help="also run Q followed by PURLOCK's secret diagonal scale")
    ap.add_argument("--groups", type=int, default=64, help="reweighting groups for --scale")
    ap.add_argument("--out", default=None, help="results JSON (appended)")
    ap.add_argument("--tag", default=None, help="name prefix, default = dataset (+ /beamK)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest(a)
    if a.out is None:
        ap.error("--out is required")

    from transformers import AutoTokenizer, MarianMTModel
    tag = a.tag or (a.dataset + (f"/beam{a.beams}" if a.beams > 1 else ""))
    tok = AutoTokenizer.from_pretrained(a.model)
    model = MarianMTModel.from_pretrained(a.model)
    texts = load_texts(a.dataset, a.n)
    enc = tok(texts, truncation=True, max_length=a.max_len, padding=True, return_tensors="pt")
    batches = batchify(enc["input_ids"], enc["attention_mask"], a.bs)
    print(f"{tag}: {a.model} d_model={model.config.d_model} texts={len(texts)} beams={a.beams} device={DEV}",
          flush=True)
    R = Results(a.out)
    decode = lambda t: tok.decode(t, skip_special_tokens=True)
    res = run(model, batches, decode, a, R, tag)
    r0 = res[a.seeds[0]]
    for i in range(min(3, len(texts))):
        print(f"--- [{i}] src: {texts[i][:160]}\n    plain: {decode(r0['plain'][i])[:160]}\n"
              f"    obf:   {decode(r0['obf'][i])[:160]}", flush=True)


if __name__ == "__main__":
    main()
