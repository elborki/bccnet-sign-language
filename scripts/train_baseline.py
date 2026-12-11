r"""
train_baseline.py  —  Step 3: baselines on KArSL-100 keypoints (reproduction of Alyami, Luqman & Hammoudeh, TALLIP 2024).

Input features follow the paper:
  * 30 frames per sample, sampled at equal intervals (shorter samples padded by repeating the last frame)
  * 53 keypoints x (x, y): 21 left hand + 21 right hand + 11 face points (MediaPipe pose 0..10)
  * missing hands = zeros
  * optional augmentation (--aug): one random rotation (+-5 deg) and one random scale per sample

Evaluation modes:
  --mode sd               signer-dependent: train on the official 'train' folders, test on 'test' folders
  --mode si --test 02     signer-independent: train on all samples of the other signers, test on signer 02
  10% of the training samples are held out as validation for early stopping (never the test signer).

Models (course rubric: MLP, CNN, RNN, Transformer):  --model mlp | cnn | lstm | transformer

Results are appended to results/results.jsonl (one line per run). Nothing else is written,
except a cache file data/cache/karsl100_<N>.npz (rebuilt automatically when the number of files changes).

Examples (PowerShell, from the project folder, with the PyTorch venv):
  & $py .\scripts\train_baseline.py --mode sd --signers 01 --model transformer
  & $py .\scripts\train_baseline.py --mode si --test 02 --model transformer --aug
"""
import argparse
import json
import time
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

T_FRAMES = 30
FACE_IDX = list(range(11))


# ----------------------------------------------------------------------------- data
def sample_idx(n, T=T_FRAMES):
    if n >= T:
        return np.floor(np.arange(T) * n / T).astype(int)
    return np.concatenate([np.arange(n), np.full(T - n, n - 1)]).astype(int)


def build_cache(kp_root: Path, cache_dir: Path, name: str = "karsl100"):
    files = sorted(kp_root.rglob("*.npz"))
    if not files:
        raise SystemExit(f"No .npz files under {kp_root}")
    cache = cache_dir / f"{name}_{len(files)}.npz"
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    print(f"Building cache from {len(files)} files (one time only) ...")
    pose, lh, rh, lok, rok, signer, split, sign, nf = [], [], [], [], [], [], [], [], []
    for i, f in enumerate(files):
        z = np.load(f)
        n = int(z["n_frames"])
        if n == 0:
            continue
        idx = sample_idx(n)
        pose.append(z["pose"][idx]); lh.append(z["lhand"][idx]); rh.append(z["rhand"][idx])
        lok.append(z["lhand_ok"][idx]); rok.append(z["rhand_ok"][idx])
        signer.append(str(z["signer"])); split.append(str(z["split"])); sign.append(str(z["sign"]))
        nf.append(n)
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(files)}")
    d = dict(pose=np.stack(pose), lhand=np.stack(lh), rhand=np.stack(rh),
             lhand_ok=np.stack(lok), rhand_ok=np.stack(rok),
             signer=np.array(signer), split=np.array(split), sign=np.array(sign), n_frames=np.array(nf))
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(cache.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **d)
    tmp.replace(cache)
    return d


NORMS = ("none", "center", "center_hand")


def features(d, norm="none"):
    """(N, 30, 53, 2): 21 left-hand + 21 right-hand + 11 face points; x, y only. Missing hands = 0.
    norm = none        : raw MediaPipe image coordinates in [0, 1] (as in Alyami et al. 2024)
           center      : subtract the signer's body centre (per-sample median of the shoulder midpoint) and
                         divide by the per-sample median shoulder width -> removes where the person sits
                         in the image and how big they appear
           center_hand : as 'center', and additionally every hand point except the wrist is expressed relative
                         to its wrist and divided by that hand's median palm length (wrist -> middle-finger base)
                         -> hand SHAPE independent of hand position and hand size"""
    face = d["pose"][:, :, FACE_IDX, :2]
    X = np.concatenate([d["lhand"][..., :2], d["rhand"][..., :2], face], axis=2).astype(np.float32)
    if norm == "none":
        return X
    sh = d["pose"][:, :, 11:13, :2]                                            # (N, T, 2 shoulders, 2)
    center = np.median(sh.mean(2), axis=1)                                     # (N, 2)
    width = np.maximum(np.median(np.linalg.norm(sh[:, :, 0] - sh[:, :, 1], axis=-1), axis=1), 1e-3)  # (N,)
    Xn = (X - center[:, None, None, :]) / width[:, None, None, None]
    if norm == "center_hand":
        import warnings
        for start, ok in ((0, d["lhand_ok"]), (21, d["rhand_ok"])):
            H = X[:, :, start:start + 21]
            palm = np.where(ok, np.linalg.norm(H[:, :, 9] - H[:, :, 0], axis=-1), np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(palm, axis=1)
            med = np.where(np.isfinite(med) & (med > 1e-4), med, 1.0)
            Xn[:, :, start + 1:start + 21] = (H[:, :, 1:] - H[:, :, :1]) / med[:, None, None, None]
    Xn[:, :, 0:21] *= d["lhand_ok"][..., None, None]
    Xn[:, :, 21:42] *= d["rhand_ok"][..., None, None]
    return Xn.astype(np.float32)


PARTS = {"all": list(range(53)), "hands": list(range(42)), "face": list(range(42, 53))}


def select_parts(X, parts="all"):
    """keep only some keypoints: all = 53, hands = 42 (both hands), face = 11 face points."""
    return X if parts == "all" else X[:, :, PARTS[parts]]


def hand_flags(d):
    """(N, 30, 2): 1 if the left / right hand was detected in that frame, else 0."""
    return np.stack([d["lhand_ok"], d["rhand_ok"]], -1).astype(np.float32)


def make_input(xb, fb):
    """flatten keypoints per frame and append the hand-detected flags if given."""
    inp = xb.flatten(2)
    return inp if fb is None else torch.cat([inp, fb], -1)


def augment(x, c0=0.5):
    """x: (B, T, K, 2) on GPU. Same rotation/scale for all frames of a sample; zeros (missing) stay zero.
    Rotation/scaling is about c0 (0.5 = image centre for raw coordinates, 0 = body centre for normalised ones)."""
    B = x.shape[0]
    mask = (x.abs().sum(-1, keepdim=True) > 0).float()
    ang = (torch.rand(B, device=x.device) * 10 - 5) * np.pi / 180
    sc = torch.rand(B, device=x.device) * 0.4 + 0.8
    c, s = torch.cos(ang) * sc, torch.sin(ang) * sc
    R = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)  # (B,2,2)
    xc = x - c0
    out = torch.einsum("btkd,bed->btke", xc, R) + c0
    return out * mask


# ----------------------------------------------------------------------------- nuisance interventions
# MediaPipe hand topology: 20 bones (parent, child), parents always listed before their children
HAND_BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
              (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]
HAND_OFFSETS = (0, 21)          # left hand = keypoints 0..20, right hand = 21..41 (same for parts=all and hands)


def sample_bone_lengths(X, d):
    """(N, 2, 20): per sample and hand, median length of each bone over the frames where the hand is detected
    (in the coordinates the model sees). NaN if the hand is never detected."""
    import warnings
    out = np.full((len(X), 2, len(HAND_BONES)), np.nan, np.float32)
    for h, (off, ok) in enumerate(zip(HAND_OFFSETS, (d["lhand_ok"], d["rhand_ok"]))):
        H = X[:, :, off:off + 21]
        L = np.stack([np.linalg.norm(H[:, :, c] - H[:, :, p], axis=-1) for p, c in HAND_BONES], -1)  # (N,T,20)
        L = np.where(ok[..., None], L, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out[:, h] = np.nanmedian(L, axis=1)
    return out


@torch.no_grad()
def retarget(x, ratio):
    """Body-swap: keep every bone's DIRECTION (the sign), multiply its LENGTH by ratio (the body), rebuild the
    hand from the wrist outwards. x: (B,T,K,2); ratio: (B,2,20). Missing (all-zero) hands stay zero."""
    out = x.clone()
    for h, off in enumerate(HAND_OFFSETS):
        H = x[:, :, off:off + 21]
        new = H.clone()
        for bi, (p, c) in enumerate(HAND_BONES):
            new[:, :, c] = new[:, :, p] + (H[:, :, c] - H[:, :, p]) * ratio[:, h, bi, None, None]
        present = (H.abs().sum(-1, keepdim=True) > 0).float()
        out[:, :, off:off + 21] = new * present
    return out


@torch.no_grad()
def bone_ratio(mode, self_len, signer_len, gen):
    """(B,2,20) length multipliers.
    random : every bone independently scaled by U[0.8, 1.2]                       (control: random proportions)
    signer : target = geometric interpolation/extrapolation between the median bone lengths of two random
             training signers, alpha ~ U[-0.25, 1.25]; ratio = target / this sample's own length  (Body-Swap)"""
    B = self_len.shape[0]
    dev = self_len.device
    if mode == "random":
        return torch.rand(B, 2, len(HAND_BONES), device=dev, generator=gen) * 0.4 + 0.8
    S = signer_len.shape[0]
    i = torch.randint(0, S, (B,), device=dev, generator=gen)
    j = torch.randint(0, S, (B,), device=dev, generator=gen)
    alpha = (torch.rand(B, 1, 1, device=dev, generator=gen) * 1.5 - 0.25)
    logt = (1 - alpha) * torch.log(signer_len[i]) + alpha * torch.log(signer_len[j])
    r = torch.exp(logt) / self_len
    return torch.nan_to_num(r, nan=1.0).clamp(0.6, 1.6)


@torch.no_grad()
def tempo_warp(x, f, gen, amount=0.15):
    """Signing-speed change: re-sample the 30 frames from a randomly stretched/compressed window
    (start and end each moved by up to +-15% of the clip, nearest frame). Flags are warped identically."""
    B, T = x.shape[:2]
    dev = x.device
    a = (torch.rand(B, device=dev, generator=gen) * 2 - 1) * amount * (T - 1)
    b = (T - 1) + (torch.rand(B, device=dev, generator=gen) * 2 - 1) * amount * (T - 1)
    steps = torch.linspace(0, 1, T, device=dev)
    idx = (a[:, None] + (b - a)[:, None] * steps[None]).round().clamp(0, T - 1).long()
    ar = torch.arange(B, device=dev)[:, None]
    return x[ar, idx], (None if f is None else f[ar, idx])


def sym_kl(l1, l2):
    p1, p2 = F.log_softmax(l1, -1), F.log_softmax(l2, -1)
    return 0.5 * (F.kl_div(p1, p2, log_target=True, reduction="batchmean")
                  + F.kl_div(p2, p1, log_target=True, reduction="batchmean"))


# ----------------------------------------------------------------------------- models
class MLP(nn.Module):
    def __init__(self, D, C):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(T_FRAMES * D, 512), nn.ReLU(), nn.Dropout(0.4),
                                 nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.4), nn.Linear(256, C))

    def forward(self, x):
        return self.net(x)


class CNN1D(nn.Module):
    def __init__(self, D, C):
        super().__init__()
        def blk(i, o, k):
            return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.ReLU(), nn.Dropout(0.2))
        self.net = nn.Sequential(blk(D, 128, 5), blk(128, 128, 5), blk(128, 256, 3), blk(256, 256, 3))
        self.head = nn.Sequential(nn.Dropout(0.4), nn.Linear(256, C))

    def forward(self, x):
        h = self.net(x.transpose(1, 2))          # (B, 256, T)
        return self.head(h.mean(-1))


class LSTMNet(nn.Module):
    def __init__(self, D, C):
        super().__init__()
        self.lstm = nn.LSTM(D, 128, num_layers=2, batch_first=True, dropout=0.25)
        self.head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.4), nn.Linear(64, C))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


class TransformerNet(nn.Module):
    def __init__(self, D, C, d_model=256, layers=4, heads=8):
        super().__init__()
        self.inp = nn.Linear(D, d_model)
        self.pos = nn.Parameter(torch.zeros(1, T_FRAMES, d_model))
        nn.init.normal_(self.pos, std=0.02)
        enc = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=512, dropout=0.25,
                                         batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 128), nn.ReLU(),
                                  nn.Dropout(0.4), nn.Linear(128, C))

    def forward(self, x):
        h = self.enc(self.inp(x) + self.pos)
        return self.head(h.mean(1))


MODELS = dict(mlp=MLP, cnn=CNN1D, lstm=LSTMNet, transformer=TransformerNet)


# ----------------------------------------------------------------------------- training
@torch.no_grad()
def evaluate(model, X, y, Fl=None, bs=512):
    model.eval()
    correct = 0
    for i in range(0, len(X), bs):
        fb = None if Fl is None else Fl[i:i + bs]
        correct += (model(make_input(X[i:i + bs], fb)).argmax(1) == y[i:i + bs]).sum().item()
    return correct / max(len(X), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kp", default="data/keypoints/KArSL-100")
    ap.add_argument("--name", default="karsl100", help="dataset name for the cache file, e.g. lsa64")
    ap.add_argument("--mode", choices=["sd", "si"], required=True)
    ap.add_argument("--signers", default="", help="comma list, e.g. 01 or 01,02,03 (default: all found)")
    ap.add_argument("--test", default="", help="test signer for --mode si, e.g. 02")
    ap.add_argument("--model", choices=list(MODELS), default="transformer")
    ap.add_argument("--aug", action="store_true")
    ap.add_argument("--norm", choices=NORMS, default="none", help="coordinate normalisation (see features())")
    ap.add_argument("--flags", action="store_true", help="append 2 per-frame inputs: left/right hand detected")
    ap.add_argument("--parts", choices=list(PARTS), default="all", help="keypoints used: all | hands | face")
    ap.add_argument("--bone", choices=["none", "random", "signer"], default="none",
                    help="hand-proportion intervention: random per-bone scaling (control) or Body-Swap to training signers")
    ap.add_argument("--tempo", action="store_true", help="signing-speed intervention (temporal stretch/compress)")
    ap.add_argument("--cons", type=float, default=0.0,
                    help="consistency weight: >0 trains on (original, intervened) pairs with CE on both + cons*symKL; "
                         "without --bone/--tempo the pair is two independent global augmentations (control)")
    ap.add_argument("--n-train-signers", type=int, default=0,
                    help="SI only: train on a random subset of K of the remaining signers (same subset for the same "
                         "seed and test signer, so configs stay paired). 0 = all")
    ap.add_argument("--twoview", action="store_true",
                    help="use the two-view training path even with --cons 0 (CE on both views, no KL): "
                         "matched-compute 'batch augmentation' control")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/results.jsonl")
    ap.add_argument("--save", default="", help="optional path to save the best checkpoint, e.g. checkpoints/si_t01_transformer_s0.pt")
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    d = build_cache(Path(a.kp), Path("data/cache"), a.name)
    signs = sorted(set(d["sign"]))
    y_all = np.array([signs.index(s) for s in d["sign"]])
    X_all = select_parts(features(d, a.norm), a.parts)
    F_all = hand_flags(d) if a.flags else None
    found = sorted(set(d["signer"]))
    use = a.signers.split(",") if a.signers else found
    sel = np.isin(d["signer"], use)

    if a.mode == "sd":
        tr = sel & (d["split"] == "train")
        te = sel & (d["split"] == "test")
        tag = f"SD signers={','.join(use)}"
    else:
        if not a.test or a.test not in found:
            raise SystemExit(f"--mode si needs --test <signer>; signers found: {found}")
        if len(set(use) - {a.test}) == 0:
            raise SystemExit("Need at least one training signer different from the test signer.")
        tr = sel & (d["signer"] != a.test)
        te = d["signer"] == a.test
        if a.n_train_signers:
            cand = sorted(set(d["signer"][tr]))
            if a.n_train_signers > len(cand):
                raise SystemExit(f"--n-train-signers {a.n_train_signers} > available {len(cand)}")
            keep = sorted(np.random.RandomState(1000 * a.seed + int(a.test)).choice(cand, a.n_train_signers, replace=False))
            tr = tr & np.isin(d["signer"], keep)
        tag = f"SI test={a.test} train={','.join(sorted(set(d['signer'][tr])))}"

    tr_idx = np.where(tr)[0]
    rng = np.random.RandomState(a.seed)
    rng.shuffle(tr_idx)
    n_val = max(1, int(0.1 * len(tr_idx)))
    va_idx, tr_idx = tr_idx[:n_val], tr_idx[n_val:]
    te_idx = np.where(te)[0]
    print(f"{tag} | model={a.model} aug={a.aug} norm={a.norm} flags={a.flags} parts={a.parts} "
          f"bone={a.bone} tempo={a.tempo} cons={a.cons} | train {len(tr_idx)}  val {len(va_idx)}  test {len(te_idx)}  classes {len(signs)}")

    to = lambda idx: (torch.tensor(X_all[idx], device=dev), torch.tensor(y_all[idx], device=dev),
                      None if F_all is None else torch.tensor(F_all[idx], device=dev))
    Xtr, ytr, Ftr = to(tr_idx); Xva, yva, Fva = to(va_idx); Xte, yte, Fte = to(te_idx)
    D = X_all.shape[2] * X_all.shape[3] + (2 if a.flags else 0)
    c0 = 0.5 if a.norm == "none" else 0.0
    gen = torch.Generator(device=dev); gen.manual_seed(a.seed)
    nuisance = a.bone != "none" or a.tempo
    if a.bone != "none" and a.parts == "face":
        raise SystemExit("--bone needs hand keypoints (--parts all or hands)")
    if (a.cons > 0 or a.twoview) and not nuisance and not a.aug:
        raise SystemExit("--cons needs an intervention (--bone / --tempo) or --aug (two independent augmented views)")
    if a.bone != "none":
        bl = sample_bone_lengths(X_all, d)                                       # (N,2,20)
        train_signers = sorted(set(d["signer"][tr_idx]) | set(d["signer"][va_idx]))
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sig_len = np.stack([np.nanmedian(bl[tr_idx[d["signer"][tr_idx] == sg]], axis=0)
                                for sg in train_signers])                         # (S,2,20) from TRAINING samples only
            print("Median hand-bone length per training signer (mean over bones, left/right): " +
                  ", ".join(f"{sg}: {np.nanmean(sig_len[k, 0]):.4f}/{np.nanmean(sig_len[k, 1]):.4f}" for k, sg in enumerate(train_signers)))
        BL_tr = torch.tensor(bl[tr_idx], device=dev)
        SIG = torch.tensor(np.nan_to_num(sig_len, nan=1.0), device=dev)

    def intervene(xb, fb, b):
        if a.bone != "none":
            xb = retarget(xb, bone_ratio(a.bone, BL_tr[b], SIG, gen))
        if a.tempo:
            xb, fb = tempo_warp(xb, fb, gen)
        return xb, fb

    model = MODELS[a.model](D, len(signs)).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)

    best_va, best_state, best_ep, bad = -1, None, 0, 0
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr), device=dev)
        tot = 0.0
        for i in range(0, len(perm), a.bs):
            b = perm[i:i + a.bs]
            xb, fb = Xtr[b], (None if Ftr is None else Ftr[b])
            if a.cons > 0 or a.twoview:           # two views (intervened if --bone/--tempo, else just a 2nd aug draw)
                x2, f2 = intervene(xb, fb, b)
                if a.aug:
                    xb, x2 = augment(xb, c0), augment(x2, c0)
                l1, l2 = model(make_input(xb, fb)), model(make_input(x2, f2))
                loss = 0.5 * (F.cross_entropy(l1, ytr[b]) + F.cross_entropy(l2, ytr[b])) + a.cons * sym_kl(l1, l2)
            else:
                if nuisance:                      # augmentation only: intervene on a random half of the batch
                    m = torch.rand(len(b), device=dev, generator=gen) < 0.5
                    if m.any():
                        xi, fi = intervene(xb[m], None if fb is None else fb[m], b[m])
                        xb = xb.clone(); xb[m] = xi
                        if fb is not None:
                            fb = fb.clone(); fb[m] = fi
                if a.aug:
                    xb = augment(xb, c0)
                loss = F.cross_entropy(model(make_input(xb, fb)), ytr[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        va = evaluate(model, Xva, yva, Fva)
        if va > best_va:
            best_va, best_ep, bad = va, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if ep % 10 == 0 or ep == 1:
            print(f"  ep {ep:3d}  loss {tot / len(perm):.3f}  val {100 * va:.2f}%  best {100 * best_va:.2f}% (ep {best_ep})")
        if bad >= a.patience:
            break

    model.load_state_dict(best_state)
    te_acc = evaluate(model, Xte, yte, Fte)
    mins = (time.time() - t0) / 60
    print(f"\nRESULT  {tag}  model={a.model} aug={a.aug} norm={a.norm} flags={a.flags} parts={a.parts} bone={a.bone} tempo={a.tempo} cons={a.cons} twoview={a.twoview}  val {100 * best_va:.2f}%  TEST {100 * te_acc:.2f}%  "
          f"(best epoch {best_ep}, {n_params / 1e6:.2f}M params, {mins:.1f} min)")

    if a.save:
        sp = Path(a.save)
        sp.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(state=best_state, model=a.model, D=D, C=len(signs), signs=signs, args=vars(a),
                        test_acc=te_acc), sp)
        print(f"Checkpoint saved: {sp}")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M"), mode=a.mode, signers=use, test=a.test,
                                 model=a.model, aug=a.aug, norm=a.norm, flags=a.flags, parts=a.parts, bone=a.bone, tempo=a.tempo, cons=a.cons, twoview=bool(a.twoview or a.cons > 0), v=2,
                                 n_train_signers=a.n_train_signers, seed=a.seed, lr=a.lr, val=best_va, test_acc=te_acc,
                                 best_epoch=best_ep, n_train=len(tr_idx), n_test=len(te_idx),
                                 params=n_params, minutes=round(mins, 2))) + "\n")


if __name__ == "__main__":
    main()
