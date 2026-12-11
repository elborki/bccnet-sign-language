r"""
extract_video.py  —  MediaPipe Holistic keypoints from VIDEO files (e.g. LSA64), same output format as
extract_keypoints.py, so train_baseline.py / probe_signer.py work unchanged.

Input : a folder (searched recursively) of videos named  <sign>_<signer>_<repetition>.<ext>   e.g. 001_003_002.mp4
Output: <out_root>/<signer, 2 digits>/<train|test>/<sign>/<video stem>.npz
        split: repetition == --test-rep  -> "test", otherwise "train"   (only used for signer-dependent runs;
        signer-independent runs use all repetitions of the held-out signer)

Speed options: --stride 2 keeps every 2nd frame (60 fps -> 30 fps); --max-width 960 downsizes frames before MediaPipe.

Safety: never modifies the videos; never overwrites an existing .npz (resumable); writes .tmp then renames.

Usage (PowerShell):
  .\.venv_mp\Scripts\python.exe .\scripts\extract_video.py .\data\LSA64\all_cut .\data\keypoints\LSA64 --workers 4 --limit 20
  .\.venv_mp\Scripts\python.exe .\scripts\extract_video.py .\data\LSA64\all_cut .\data\keypoints\LSA64 --workers 4
"""
import os

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import re
import time
import argparse
import traceback
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import cv2

VID_EXT = (".mp4", ".avi", ".mov", ".mkv", ".webm")
NAME_RE = re.compile(r"^(\d+)_(\d+)_(\d+)")
CFG = {}


def _init(cfg):
    CFG.update(cfg)
    import warnings
    warnings.filterwarnings("ignore")


def parse(stem):
    m = NAME_RE.match(stem)
    if not m:
        return None
    sign, signer, rep = (int(g) for g in m.groups())
    return f"{sign:03d}", f"{signer:02d}", rep


def out_path_for(video: Path, out_root: Path, test_rep: int):
    p = parse(video.stem)
    if p is None:
        return None
    sign, signer, rep = p
    split = "test" if rep == test_rep else "train"
    return out_root / signer / split / sign / (video.stem + ".npz"), sign, signer, split


def _to_array(lms, n, dims):
    a = np.zeros((n, dims), np.float32)
    if lms is None:
        return a, False
    for i, p in enumerate(lms.landmark):
        a[i, 0], a[i, 1], a[i, 2] = p.x, p.y, p.z
        if dims == 4:
            a[i, 3] = p.visibility
    return a, True


def process(video_str):
    import mediapipe as mp
    video = Path(video_str)
    out, sign, signer, split = out_path_for(video, Path(CFG["out_root"]), CFG["test_rep"])
    if out.exists():
        return ("skip", video_str, 0)
    try:
        cap = cv2.VideoCapture(str(video))
        poses, lhs, rhs, pok, lok, rok = [], [], [], [], [], []
        k = 0
        with mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=1) as h:
            while True:
                ok, img = cap.read()
                if not ok:
                    break
                k += 1
                if (k - 1) % CFG["stride"]:
                    continue
                if CFG["max_width"] and img.shape[1] > CFG["max_width"]:
                    s = CFG["max_width"] / img.shape[1]
                    img = cv2.resize(img, (CFG["max_width"], int(round(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
                r = h.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                a, o = _to_array(r.pose_landmarks, 33, 4); poses.append(a); pok.append(o)
                a, o = _to_array(r.left_hand_landmarks, 21, 3); lhs.append(a); lok.append(o)
                a, o = _to_array(r.right_hand_landmarks, 21, 3); rhs.append(a); rok.append(o)
        cap.release()
        T = len(poses)
        if T == 0:
            return ("error", video_str, "no frames could be read")
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".tmp")
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, pose=np.stack(poses), lhand=np.stack(lhs), rhand=np.stack(rhs),
                                pose_ok=np.array(pok), lhand_ok=np.array(lok), rhand_ok=np.array(rok),
                                signer=signer, split=split, sign=sign, sample=video.stem, n_frames=T)
        os.replace(tmp, out)
        return ("done", video_str, T)
    except Exception:
        return ("error", video_str, traceback.format_exc())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_root")
    ap.add_argument("out_root")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--stride", type=int, default=2, help="keep every n-th frame (LSA64 is 60 fps)")
    ap.add_argument("--max-width", type=int, default=960, help="downscale wider frames to this width (0 = keep)")
    ap.add_argument("--test-rep", type=int, default=5, help="repetition number used as the signer-dependent test split")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    in_root, out_root = Path(a.in_root).resolve(), Path(a.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    videos = sorted(p for p in in_root.rglob("*") if p.suffix.lower() in VID_EXT)
    bad = [v for v in videos if parse(v.stem) is None]
    videos = [v for v in videos if parse(v.stem) is not None]
    print(f"Videos found: {len(videos)}" + (f"  (ignored {len(bad)} with unexpected names, e.g. {bad[0].name})" if bad else ""))
    if videos:
        signs = sorted({parse(v.stem)[0] for v in videos}); signers = sorted({parse(v.stem)[1] for v in videos})
        print(f"  signs: {len(signs)}  signers: {len(signers)} ({', '.join(signers)})")
    pending = [v for v in videos if not out_path_for(v, out_root, a.test_rep)[0].exists()]
    print(f"Already extracted: {len(videos) - len(pending)} | pending: {len(pending)}")
    if a.limit:
        pending = pending[: a.limit]
        print(f"Test run: processing only {len(pending)} videos")
    if not pending:
        return

    cfg = dict(out_root=str(out_root), stride=a.stride, max_width=a.max_width, test_rep=a.test_rep)
    err_log = out_root / "errors.txt"
    done = errors = frames = 0
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(cfg,)) as pool:
        for status, path, info in pool.imap_unordered(process, [str(p) for p in pending], chunksize=1):
            if status == "done":
                done += 1; frames += info
            elif status == "error":
                errors += 1
                with open(err_log, "a", encoding="utf-8") as fh:
                    fh.write(f"{path}\n{info}\n")
            n = done + errors
            if n % 20 == 0 or n == len(pending):
                el = time.time() - t0
                print(f"  {n}/{len(pending)}  errors={errors}  {frames / max(el, 1e-9):.1f} frames/s  "
                      f"elapsed {el / 60:.1f} min  ETA {el / n * (len(pending) - n) / 60:.1f} min", flush=True)

    print(f"\nFinished: {done} saved, {errors} errors" + (f" (see {err_log})" if errors else ""))
    files = sorted(out_root.rglob("*.npz"))
    if files:
        z = np.load(files[0])
        print(f"Example file: {files[0].name}  n_frames={int(z['n_frames'])}")
        for k in ("pose", "lhand", "rhand"):
            print(f"  {k:5s} {z[k].shape}  detected in {100 * z[k + '_ok'].mean():.0f}% of frames")
        lr = np.mean([np.load(f)["lhand_ok"].mean() for f in files[:200]])
        rr = np.mean([np.load(f)["rhand_ok"].mean() for f in files[:200]])
        print(f"Hand detection over first {min(200, len(files))} files: left {100 * lr:.1f}%  right {100 * rr:.1f}%")


if __name__ == "__main__":
    main()
