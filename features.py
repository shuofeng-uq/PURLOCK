"""Step 1 (data owner): run the feature extraction module N_f once and cache (f_e, f_i).

Image examples
    python features.py --dataset cifar10 --model resnet18 --weights imagenet --fe layer1 --fi layer2 \
        --data ./data --public cifar100 --keep-images --out cache/cifar10_resnet18_l1_l2.pt
    python features.py --dataset cifar10 --model tinycnn --weights random --out cache/cifar10_tinycnn.pt
Text examples
    python features.py --dataset sst  --model bert --fe 1 --fi 12 --out cache/sst_bert_1_12.pt
    python features.py --dataset imdb --model t5   --fe 1 --fi 12 --max-len 256 --out cache/imdb_t5.pt

All tensors are stored in fp16 (features) / int64 (labels) / uint8 (images).
Text features are mean-pooled over non-padding tokens of the given hidden layer
(hidden_states[0] is the embedding output, hidden_states[k] the k-th encoder layer).
"""
import argparse, os, pickle, tarfile, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ================================================================ image data
def _cifar_pickles(root, name):
    """Download (via torchvision) and read the raw CIFAR pickles; returns dict of splits."""
    import torchvision
    if name == "cifar10":
        torchvision.datasets.CIFAR10(root, train=True, download=True)
        base, files, lab = "cifar-10-batches-py", {"train": [f"data_batch_{i}" for i in range(1, 6)], "test": ["test_batch"]}, b"labels"
    else:
        torchvision.datasets.CIFAR100(root, train=True, download=True)
        base, files, lab = "cifar-100-python", {"train": ["train"], "test": ["test"]}, b"fine_labels"
    out = {}
    for split, fs in files.items():
        xs, ys, y2 = [], [], []
        for f in fs:
            with open(os.path.join(root, base, f), "rb") as fh:
                d = pickle.load(fh, encoding="bytes")
            xs.append(d[b"data"].reshape(-1, 3, 32, 32))
            ys.append(np.array(d[lab]))
            if name == "cifar100":
                y2.append(np.array(d[b"coarse_labels"]))
        out[split] = (np.concatenate(xs), np.concatenate(ys), np.concatenate(y2) if y2 else None)
    return out


def load_image_dataset(name, root):
    """Returns {"train": (x uint8 N,3,32,32, y, y2 or None), "test": (...)}"""
    if name in ("cifar10", "cifar100"):
        return _cifar_pickles(root, name)
    if name == "celeba":
        return load_celeba(root)
    if name in ("svhn", "svhn_extra"):
        import torchvision
        splits = {"train": "train", "test": "test"} if name == "svhn" else {"train": "extra"}
        out = {}
        for k, s in splits.items():
            ds = torchvision.datasets.SVHN(root, split=s, download=True)
            out[k] = (ds.data, np.asarray(ds.labels), None)
        return out
    raise ValueError(name)


CELEBA = {"ids": 500, "attr": "Male", "min_imgs": 25}


def load_celeba(root, size=32):
    """CelebA face identification (declared task: the CELEBA["ids"] identities with the most images, 80/20 split
    per identity) with an attribute (default Male) as the related undeclared task, stored in y2.
    torchvision's Google-Drive download often fails; place the files under <root>/celeba manually if needed."""
    import torchvision
    from PIL import Image
    ds = torchvision.datasets.CelebA(root, split="all", target_type=["identity", "attr"], download=True)
    ident, attr = ds.identity.flatten(), ds.attr
    a_idx = ds.attr_names.index(CELEBA["attr"])
    ids, counts = ident.unique(return_counts=True)
    keep = ids[counts >= CELEBA["min_imgs"]][counts[counts >= CELEBA["min_imgs"]].argsort(descending=True)][:CELEBA["ids"]]
    remap = {int(v): k for k, v in enumerate(keep)}
    rng = np.random.RandomState(0)
    split = {"train": [], "test": []}
    for v in keep.tolist():
        idx = torch.nonzero(ident == v).flatten().numpy()
        rng.shuffle(idx)
        n_te = max(1, len(idx) // 5)
        split["test"] += idx[:n_te].tolist(); split["train"] += idx[n_te:].tolist()
    out = {}
    for k, idxs in split.items():
        xs = []
        for i in idxs:
            im = Image.open(os.path.join(root, ds.base_folder, "img_align_celeba", ds.filename[i])).convert("RGB")
            im = im.crop((0, 20, 178, 198)).resize((size, size), Image.BILINEAR)   # 178x178 face crop
            xs.append(np.asarray(im).transpose(2, 0, 1))
        out[k] = (np.stack(xs), np.array([remap[int(ident[i])] for i in idxs]), attr[idxs, a_idx].numpy())
    return out


# ================================================================ image extractors
class TinyCNN(nn.Module):
    """TinyCNN extractor: f_e = pool(relu(conv1)), f_i = pool(relu(conv2))."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.head = nn.Linear(32 * 8 * 8, num_classes)  # only used for --weights public

    def stages(self, x):
        a = self.pool(F.relu(self.conv1(x)))
        b = self.pool(F.relu(self.conv2(a)))
        return {"layer1": a, "layer2": b}

    def forward(self, x):
        return self.head(self.stages(x)["layer2"].flatten(1))


class ResNetStages(nn.Module):
    """torchvision ResNet-18 split into stem+layer1 (= "layer1"), layer2, layer3, layer4."""

    def __init__(self, weights, num_classes=10):
        super().__init__()
        from torchvision.models import resnet18, ResNet18_Weights
        b = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if weights == "imagenet" else None)
        self.stem = nn.Sequential(b.conv1, b.bn1, b.relu, b.maxpool)
        self.layer1, self.layer2, self.layer3, self.layer4 = b.layer1, b.layer2, b.layer3, b.layer4
        self.head = nn.Linear(512, num_classes)  # only used for --weights public

    def stages(self, x):
        out, h = {}, self.stem(x)
        for n in ("layer1", "layer2", "layer3", "layer4"):
            h = getattr(self, n)(h)
            out[n] = h
        return out

    def forward(self, x):
        return self.head(F.adaptive_avg_pool2d(self.stages(x)["layer4"], 1).flatten(1))


def norm_consts(weights):
    if weights == "imagenet":
        return (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    return (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)


def to_input(xb, weights, resize):
    m, s = norm_consts(weights)
    x = xb.float().div(255)
    x = (x - torch.tensor(m, device=x.device).view(1, 3, 1, 1)) / torch.tensor(s, device=x.device).view(1, 3, 1, 1)
    if resize != 32:
        x = F.interpolate(x, size=resize, mode="bilinear", align_corners=False)
    return x


def pretrain_public(net, root, dataset, weights_tag, resize, epochs, seed):
    """Owner-side pre-training of N_f on a *public* labelled data set (never on the owner's data)."""
    torch.manual_seed(seed)
    d = load_image_dataset(dataset, root)["train"]
    x, y = torch.from_numpy(d[0]), torch.from_numpy(d[1]).long()
    net.head = nn.Linear(net.head.in_features, int(y.max()) + 1)
    net.to(DEV).train()
    opt = torch.optim.SGD(net.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.1, total_steps=epochs * ((len(y) + 127) // 128))
    for ep in range(epochs):
        perm = torch.randperm(len(y))
        for k in range(0, len(y), 128):
            idx = perm[k:k + 128]
            xb = x[idx].to(DEV)
            if True:  # standard augmentation: random crop + flip
                xb = F.pad(xb, (4, 4, 4, 4), mode="reflect")
                i, j = np.random.randint(0, 9, 2)
                xb = xb[:, :, i:i + 32, j:j + 32]
                if np.random.rand() < 0.5:
                    xb = xb.flip(3)
            loss = F.cross_entropy(net(to_input(xb, weights_tag, resize)), y[idx].to(DEV))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        print(f"  public pre-training on {dataset}: epoch {ep + 1}/{epochs} loss {loss.item():.3f}", flush=True)
    return net.eval()


@torch.no_grad()
def extract_images(net, x, fe_name, fi_name, weights, resize, bs=500):
    fes, fis = [], []
    for k in range(0, len(x), bs):
        xb = torch.from_numpy(x[k:k + bs]).to(DEV)
        st = net.stages(to_input(xb, weights, resize))
        fes.append(st[fe_name].flatten(1).half().cpu()); fis.append(st[fi_name].flatten(1).half().cpu())
    shape = lambda n: tuple(net.stages(to_input(torch.from_numpy(x[:1]).to(DEV), weights, resize))[n].shape[1:])
    return torch.cat(fes), torch.cat(fis), shape(fe_name), shape(fi_name)


# ================================================================ text
TEXT_MODELS = {"bert": "bert-base-uncased", "distilbert": "distilbert-base-uncased", "t5": "t5-base",
               "t5-small": "t5-small"}
TEXT_DATA = {"sst": ("rotten_tomatoes", "train", "test", "validation"),
             "imdb": ("imdb", "train", "test", "unsupervised")}


@torch.no_grad()
def extract_text(model_name, texts, fe_layer, fi_layer, max_len, bs=64):
    from transformers import AutoTokenizer, AutoModel, T5EncoderModel
    hf = TEXT_MODELS.get(model_name, model_name)
    tok = AutoTokenizer.from_pretrained(hf)
    enc = (T5EncoderModel if "t5" in hf else AutoModel).from_pretrained(hf).to(DEV).eval()
    fes, fis = [], []
    for k in range(0, len(texts), bs):
        b = tok(texts[k:k + bs], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(DEV)
        with torch.autocast(DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
            hs = enc(input_ids=b["input_ids"], attention_mask=b["attention_mask"], output_hidden_states=True).hidden_states
        m = b["attention_mask"].unsqueeze(-1).float()
        pool = lambda h: (h.float() * m).sum(1) / m.sum(1)
        fes.append(pool(hs[fe_layer]).half().cpu()); fis.append(pool(hs[fi_layer]).half().cpu())
    return torch.cat(fes), torch.cat(fis)


def load_text(name):
    from datasets import load_dataset
    hfname, tr, te, pub = TEXT_DATA[name]
    ds = load_dataset(hfname)
    return ds[tr], ds[te], ds[pub]


# ================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["cifar10", "cifar100", "svhn", "celeba", "sst", "imdb"])
    ap.add_argument("--celeba-ids", type=int, default=500)
    ap.add_argument("--celeba-attr", default="Male")
    ap.add_argument("--model", required=True, help="resnet18 | tinycnn | bert | distilbert | t5 | t5-small | HF name")
    ap.add_argument("--weights", default="imagenet", choices=["imagenet", "random", "public"],
                    help="image extractors: ImageNet weights, random init, or pre-training on --pretrain-on")
    ap.add_argument("--pretrain-on", default="cifar100")
    ap.add_argument("--pretrain-epochs", type=int, default=30)
    ap.add_argument("--fe", default=None, help="image: layer1..layer4; text: hidden-state index (default 1)")
    ap.add_argument("--fi", default=None, help="image: layer1..layer4; text: hidden-state index (default last)")
    ap.add_argument("--resize", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=None)
    ap.add_argument("--public", default=None,
                    help="image: public data set whose features/images the adversary holds (e.g. cifar100, svhn_extra); "
                         "text: 'auto' uses the validation/unsupervised split")
    ap.add_argument("--public-n", type=int, default=20000)
    ap.add_argument("--keep-images", action="store_true", help="store test (and public) images for inversion/WSIL")
    ap.add_argument("--data", default="./data")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    c = {"meta": vars(a).copy()}
    t0 = time.perf_counter()

    CELEBA.update(ids=a.celeba_ids, attr=a.celeba_attr)
    if a.dataset in ("cifar10", "cifar100", "svhn", "celeba"):
        fe_n, fi_n = a.fe or "layer1", a.fi or "layer2"
        d = load_image_dataset(a.dataset, a.data)
        ncls = int(d["train"][1].max()) + 1
        net = TinyCNN(ncls) if a.model == "tinycnn" else ResNetStages("imagenet" if a.weights == "imagenet" else None, ncls)
        if a.weights == "public":
            net = pretrain_public(net, a.data, a.pretrain_on, a.weights, a.resize, a.pretrain_epochs, a.seed)
        net.to(DEV).eval()
        t1 = time.perf_counter()
        for split in ("train", "test"):
            x, y, y2 = d[split]
            fe, fi, se, si = extract_images(net, x, fe_n, fi_n, a.weights, a.resize)
            c[f"fe_{split[:2]}"], c[f"fi_{split[:2]}"], c[f"y_{split[:2]}"] = fe, fi, torch.from_numpy(y).long()
            if y2 is not None:
                c[f"y2_{split[:2]}"] = torch.from_numpy(y2).long()
            if a.keep_images and split == "test":
                c["x_te"] = torch.from_numpy(x)
        c["meta"].update(fe_shape=se, fi_shape=si, extract_s=time.perf_counter() - t1)
        if a.public:
            p = load_image_dataset(a.public, a.data)["train"]
            g = np.random.RandomState(a.seed).permutation(len(p[1]))[:a.public_n]
            pfe, pfi, _, _ = extract_images(net, p[0][g], fe_n, fi_n, a.weights, a.resize)
            c["pub_fe"], c["pub_fi"] = pfe, pfi
            if a.keep_images:
                c["pub_x"] = torch.from_numpy(p[0][g])
        if a.keep_images:
            c["extractor_state"] = {k: v.cpu() for k, v in net.state_dict().items()}
    else:
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(TEXT_MODELS.get(a.model, a.model))
        n_layers = getattr(cfg, "num_hidden_layers", None) or getattr(cfg, "n_layers", None) or cfg.num_layers
        fe_l, fi_l = int(a.fe or 1), int(a.fi or n_layers)
        max_len = a.max_len or (128 if a.dataset == "sst" else 256)
        tr, te, pub = load_text(a.dataset)
        t1 = time.perf_counter()
        for split, ds in (("tr", tr), ("te", te)):
            fe, fi = extract_text(a.model, list(ds["text"]), fe_l, fi_l, max_len)
            c[f"fe_{split}"], c[f"fi_{split}"], c[f"y_{split}"] = fe, fi, torch.tensor(ds["label"]).long()
        c["meta"].update(fe_shape=(c["fe_tr"].size(1),), fi_shape=(c["fi_tr"].size(1),), fe_layer=fe_l, fi_layer=fi_l,
                         max_len=max_len, extract_s=time.perf_counter() - t1)
        if a.public:
            texts = list(pub["text"])[:a.public_n]
            c["pub_fe"], c["pub_fi"] = extract_text(a.model, texts, fe_l, fi_l, max_len)

    torch.save(c, a.out)
    print(f"saved {a.out}: f_e {tuple(c['fe_tr'].shape)}, f_i {tuple(c['fi_tr'].shape)}, "
          f"test {tuple(c['fe_te'].shape)}, total {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
