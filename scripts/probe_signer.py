r"""
probe_signer.py  —  "signer-identity probe": how easily can a simple linear classifier tell WHO is signing?

Chance level with 3 signers = 33.3%. The higher the probe accuracy, the more signer identity is present.
It is run on four kinds of representation:
  raw     : the model input itself (106 numbers per frame, averaged over the 30 frames)
  bones   : only body proportions — median length of every hand bone (2 x 20) + shoulder width,
            taken over frames where the hand is detected. Contains NO motion information.
  bones_n : the same bone lengths divided by shoulder width (removes camera distance)
  model   : the features a trained model uses just before its final layer (needs --ckpt)

Method: random stratified 70/30 split of samples, features standardised, a linear (softmax)
classifier trained on GPU; repeated for 3 split seeds; mean ± std reported. Read-only except
for appending a line per probe to results/probe.jsonl.

Usage:
  & $py .\scripts\probe_signer.py                                   (raw + bones only)
  & $py .\scripts\probe_signer.py --ckpt checkpoints\sd_transformer_s0.pt checkpoints\si_t02_transformer_s0.pt
"""
import json
import time
import warnings
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# MediaPipe hand topology: 20 bones (parent, child)
HAND_BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
              (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]


def load_tb():
    p = Path(__file__).with_name("train_baseline.py")
    spec = importlib.util.spec_from_file_location("train_baseline", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def bone_features(d):
    feats = []
    for hand, ok in (("lhand", "lhand_ok"), ("rhand", "rhand_ok")):
        X = d[hand][..., :2]                                     # (N, 30, 21, 2)
        L = np.stack([np.linalg.norm(X[:, :, c] - X[:, :, p], axis=-1) for p, c in HAND_BONES], -1)  # (N,30,20)
        m = d[ok][..., None].astype(bool)                        # (N, 30, 1)
        Lm = np.where(m, L, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # samples where a hand is never seen
            med = np.nanmedian(Lm, axis=1)                       # (N, 20)
        feats.append(np.nan_to_num(med, nan=0.0))
    sh = np.linalg.norm(d["pose"][:, :, 11, :2] - d["pose"][:, :, 12, :2], axis=-1)
    sh = np.median(sh, axis=1)[:, None]                          # (N, 1)
    raw = np.concatenate(feats + [sh], 1)
    norm = np.concatenate([f / np.maximum(sh, 1e-6) for f in feats], 1)
    return raw.astype(np.float32), norm.astype(np.float32)


def linear_probe(Z, s, seeds=(0, 1, 2), steps=500, dev="cuda"):
    classes = sorted(set(s))
    y = np.array([classes.index(v) for v in s])
    accs = []
    for seed in seeds:
        rng = np.random.RandomState(seed)
        tr, te = [], []
        for c in range(len(classes)):                            # stratified split
            idx = np.where(y == c)[0]
            rng.shuffle(idx)
            k = int(0.7 * len(idx))
            tr += list(idx[:k]); te += list(idx[k:])
        tr, te = np.array(tr), np.array(te)
        mu, sd = Z[tr].mean(0), Z[tr].std(0) + 1e-6
        Xtr = torch.tensor((Z[tr] - mu) / sd, device=dev); ytr = torch.tensor(y[tr], device=dev)
        Xte = torch.tensor((Z[te] - mu) / sd, device=dev); yte = torch.tensor(y[te], device=dev)
        torch.manual_seed(seed)
        clf = nn.Linear(Z.shape[1], len(classes)).to(dev)
        opt = torch.optim.AdamW(clf.parameters(), lr=1e-2, weight_decay=1e-3)
        for _ in range(steps):
            loss = F.cross_entropy(clf(Xtr), ytr)
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            accs.append((clf(Xte).argmax(1) == yte).float().mean().item())
    return float(np.mean(accs)), float(np.std(accs)), len(classes)


@torch.no_grad()
def model_features(tb, ckpt_path, d, dev):
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    norm = ck["args"].get("norm", "none")
    flags = ck["args"].get("flags", False)
    X = tb.select_parts(tb.features(d, norm), ck["args"].get("parts", "all"))
    Fl = torch.tensor(tb.hand_flags(d), device=dev) if flags else None
    model = tb.MODELS[ck["model"]](ck["D"], ck["C"]).to(dev)
    model.load_state_dict(ck["state"])
    model.eval()
    last = [m for m in model.modules() if isinstance(m, nn.Linear)][-1]   # final classification layer
    store = []
    h = last.register_forward_hook(lambda mod, inp, out: store.append(inp[0].detach().cpu()))
    Xt = torch.tensor(X, device=dev)
    for i in range(0, len(Xt), 512):
        model(tb.make_input(Xt[i:i + 512], None if Fl is None else Fl[i:i + 512]))
    h.remove()
    return torch.cat(store).numpy().astype(np.float32), ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kp", default="data/keypoints/KArSL-100")
    ap.add_argument("--name", default="karsl100", help="dataset name for the cache file, e.g. lsa64")
    ap.add_argument("--ckpt", nargs="*", default=[])
    ap.add_argument("--out", default="results/probe.jsonl")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    tb = load_tb()
    d = tb.build_cache(Path(a.kp), Path("data/cache"), a.name)
    X = tb.features(d)                                           # (N, 30, 53, 2)
    s = d["signer"]
    print(f"Samples: {len(s)}  signers: {', '.join(sorted(set(map(str, s))))}  chance = {100 / len(set(s)):.1f}%\n")

    reps = {"raw (input, time-averaged)": X.reshape(len(X), 30, -1).mean(1)}
    for nm in ("center", "center_hand"):
        reps[f"raw, norm={nm} (time-averaged)"] = tb.features(d, nm).reshape(len(X), 30, -1).mean(1)
    for pt in ("hands", "face"):
        Xp = tb.select_parts(tb.features(d, "center"), pt)
        reps[f"raw, norm=center, parts={pt} (time-avg)"] = Xp.reshape(len(X), 30, -1).mean(1)
    braw, bnorm = bone_features(d)
    reps["bones (raw lengths, no motion)"] = braw
    reps["bones_n (lengths / shoulder width)"] = bnorm
    meta = {}
    for c in a.ckpt:
        Z, ck = model_features(tb, c, d, dev)
        name = f"model: {Path(c).name}"
        reps[name] = Z
        meta[name] = dict(model=ck["model"], mode=ck["args"]["mode"], test=ck["args"]["test"],
                          aug=ck["args"]["aug"], norm=ck["args"].get("norm", "none"),
                          flags=ck["args"].get("flags", False), parts=ck["args"].get("parts", "all"), seed=ck["args"]["seed"], test_acc=ck["test_acc"])

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    print(f"{'Representation':55s} {'dim':>5s}  signer-probe acc (mean ± std, 3 splits)")
    for name, Z in reps.items():
        m, sd, k = linear_probe(Z, s, dev=dev)
        extra = f"   [sign acc of that model on its test set: {100 * meta[name]['test_acc']:.2f}%]" if name in meta else ""
        print(f"{name:55s} {Z.shape[1]:5d}  {100 * m:6.2f} ± {100 * sd:.2f}{extra}")
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M"), rep=name, dim=int(Z.shape[1]),
                                     probe_acc=m, probe_std=sd, n_signers=k, **meta.get(name, {}))) + "\n")


if __name__ == "__main__":
    main()
