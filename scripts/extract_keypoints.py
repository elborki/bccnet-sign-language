"""
extract_keypoints.py  —  Step 2: run MediaPipe Holistic on every KArSL frame folder and save keypoints.

Input  (one folder per sample, JPG frames inside):
    <in_root>/<signer>/<split>/0071-0170/<sign>/<sample>_c/<sample>_c_0001.jpg ...
Output (one compressed file per sample, same layout):
    <out_root>/<signer>/<split>/<sign>/<sample>_c.npz
    arrays inside:
        pose   (T, 33, 4)  x, y, z, visibility   (body + 11 face points 0..10)
        lhand  (T, 21, 3)  x, y, z               (zeros where not detected)
        rhand  (T, 21, 3)
        pose_ok, lhand_ok, rhand_ok  (T,) bool   (True = detected in that frame)
        signer, split, sign, sample, n_frames

Safety:
  * Never modifies or deletes the input frames.
  * Never overwrites: a sample whose .npz already exists is skipped, so the script can be
    stopped (Ctrl+C) and restarted at any time and it continues where it stopped.
  * Each file is written to a temporary name first, then renamed, so a stop never leaves a half file.

Usage (PowerShell), test run on 40 samples first:
  .\.venv_mp\Scripts\python.exe .\scripts\extract_keypoints.py .\data\KArSL-100 .\data\keypoints\KArSL-100 --workers 4 --limit 40
Full run:
  .\.venv_mp\Scripts\python.exe .\scripts\extract_keypoints.py .\data\KArSL-100 .\data\keypoints\KArSL-100 --workers 4
"""
import os

os.environ.setdefault("GLOG_minloglevel", "2")      # hide MediaPipe W0000 spam
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import sys
import time
import argparse
import traceback
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import cv2

IMG_EXT = (".jpg", ".jpeg", ".png")
IN_ROOT = None
OUT_ROOT = None


def _init(in_root, out_root):
    global IN_ROOT, OUT_ROOT
    IN_ROOT, OUT_ROOT = Path(in_root), Path(out_root)
    import warnings
    warnings.filterwarnings("ignore")


def out_path_for(sample_dir: Path, in_root: Path, out_root: Path) -> Path:
    rel = sample_dir.relative_to(in_root).parts      # (signer, split, 0071-0170, sign, sample)
    signer, split, sign = rel[0], rel[1], rel[-2]
    return out_root / signer / split / sign / (sample_dir.name + ".npz")


def _to_array(lms, n, dims):
    a = np.zeros((n, dims), np.float32)
    if lms is None:
        return a, False
    for i, p in enumerate(lms.landmark):
        a[i, 0], a[i, 1], a[i, 2] = p.x, p.y, p.z
        if dims == 4:
            a[i, 3] = p.visibility
    return a, True


def process(sample_dir_str):
    import mediapipe as mp
    sample_dir = Path(sample_dir_str)
    out = out_path_for(sample_dir, IN_ROOT, OUT_ROOT)
    if out.exists():
        return ("skip", sample_dir_str, 0)
    try:
        frames = sorted(f for f in sample_dir.iterdir() if f.suffix.lower() in IMG_EXT)
        T = len(frames)
        pose = np.zeros((T, 33, 4), np.float32)
        lh = np.zeros((T, 21, 3), np.float32)
        rh = np.zeros((T, 21, 3), np.float32)
        pose_ok = np.zeros(T, bool)
        lh_ok = np.zeros(T, bool)
        rh_ok = np.zeros(T, bool)
        # new tracker per sample: no tracking state leaks from one sample to the next
        with mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=1) as h:
            for t, f in enumerate(frames):
                img = cv2.imread(str(f))
                if img is None:
                    continue
                r = h.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                pose[t], pose_ok[t] = _to_array(r.pose_landmarks, 33, 4)
                lh[t], lh_ok[t] = _to_array(r.left_hand_landmarks, 21, 3)
                rh[t], rh_ok[t] = _to_array(r.right_hand_landmarks, 21, 3)
        rel = sample_dir.relative_to(IN_ROOT).parts
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".tmp")
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, pose=pose, lhand=lh, rhand=rh,
                                pose_ok=pose_ok, lhand_ok=lh_ok, rhand_ok=rh_ok,
                                signer=rel[0], split=rel[1], sign=rel[-2],
                                sample=sample_dir.name, n_frames=T)
        os.replace(tmp, out)
        return ("done", sample_dir_str, T)
    except Exception:
        return ("error", sample_dir_str, traceback.format_exc())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_root")
    ap.add_argument("out_root")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="process only the first N pending samples (test run)")
    ap.add_argument("--signer", default="", help="only this signer folder, e.g. 01")
    a = ap.parse_args()

    in_root, out_root = Path(a.in_root).resolve(), Path(a.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    samples = sorted(p for p in in_root.rglob("*_c") if p.is_dir())
    if a.signer:
        samples = [p for p in samples if p.relative_to(in_root).parts[0] == a.signer]
    pending = [p for p in samples if not out_path_for(p, in_root, out_root).exists()]
    print(f"Samples found: {len(samples)} | already extracted: {len(samples) - len(pending)} | pending: {len(pending)}")
    if a.limit:
        pending = pending[: a.limit]
        print(f"Test run: processing only {len(pending)} samples")
    if not pending:
        print("Nothing to do.")
        return

    err_log = out_root / "errors.txt"
    done = errors = frames = 0
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(str(in_root), str(out_root))) as pool:
        for status, path, info in pool.imap_unordered(process, [str(p) for p in pending], chunksize=2):
            if status == "done":
                done += 1
                frames += info
            elif status == "error":
                errors += 1
                with open(err_log, "a", encoding="utf-8") as fh:
                    fh.write(f"{path}\n{info}\n")
            n = done + errors
            if n % 50 == 0 or n == len(pending):
                el = time.time() - t0
                eta = el / n * (len(pending) - n)
                print(f"  {n}/{len(pending)}  errors={errors}  {frames/el:.1f} frames/s  "
                      f"elapsed {el/60:.1f} min  ETA {eta/60:.1f} min", flush=True)

    print(f"\nFinished: {done} saved, {errors} errors" + (f" (see {err_log})" if errors else ""))
    first = next(out_root.rglob("*.npz"), None)
    if first is not None:
        z = np.load(first)
        print(f"Example file: {first.name}")
        for k in ("pose", "lhand", "rhand"):
            print(f"  {k:5s} {z[k].shape}  detected in {100*z[k + '_ok'].mean():.0f}% of frames")
        print(f"  signer={z['signer']} split={z['split']} sign={z['sign']} n_frames={z['n_frames']}")


if __name__ == "__main__":
    main()
