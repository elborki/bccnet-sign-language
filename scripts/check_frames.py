"""
check_frames.py  —  Step 1 sanity check for KArSL-100 RGB frames (no files are modified).

What it does:
  1. Counts the sample folders (each folder = one sign repetition = a sequence of JPG frames).
  2. Picks N random samples and runs MediaPipe Holistic on every frame.
  3. Reports how often MediaPipe finds the left hand, right hand, body pose and face,
     how many frames a sample has, and how long the full extraction would take.

Usage (PowerShell):
  .\.venv_mp\Scripts\python.exe .\scripts\check_frames.py .\data\KArSL-100 20
"""
import sys
import time
import random
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp


def main():
    root = Path(sys.argv[1])
    n_pick = int(sys.argv[2]) if len(sys.argv) > 2 else 20

    samples = sorted(p for p in root.rglob("*_c") if p.is_dir())
    print(f"Sample folders found: {len(samples)}")
    for split in ("train", "test"):
        k = sum(1 for p in samples if split in p.parts)
        print(f"  {split:5s}: {k}")
    signs = sorted({p.parent.name for p in samples})
    print(f"  distinct sign IDs: {len(signs)} ({signs[0]} .. {signs[-1]})" if signs else "  no signs found")
    if not samples:
        return

    random.seed(0)
    pick = random.sample(samples, min(n_pick, len(samples)))

    holistic = mp.solutions.holistic
    tot = left = right = anyhand = both = pose = face = 0
    lengths, per_sample = [], []
    t0 = time.time()
    for s in pick:
        frames = sorted(f for f in s.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
        lengths.append(len(frames))
        s_any = 0
        with holistic.Holistic(static_image_mode=False, model_complexity=1) as h:
            for f in frames:
                img = cv2.imread(str(f))
                if img is None:
                    continue
                r = h.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                l = r.left_hand_landmarks is not None
                rr = r.right_hand_landmarks is not None
                tot += 1
                left += l
                right += rr
                anyhand += (l or rr)
                both += (l and rr)
                s_any += (l or rr)
                pose += r.pose_landmarks is not None
                face += r.face_landmarks is not None
        per_sample.append(s_any / max(len(frames), 1))
    secs = time.time() - t0

    if tot == 0:
        print("No readable frames found.")
        return
    img = cv2.imread(str(next(f for f in pick[0].iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))))
    print(f"\nFrame size: {img.shape[1]}x{img.shape[0]}")
    print(f"Checked {len(pick)} samples, {tot} frames")
    print(f"Frames per sample: mean {np.mean(lengths):.1f}, min {min(lengths)}, max {max(lengths)}")
    print(f"Detection rate  left hand : {100*left/tot:5.1f}%")
    print(f"                right hand: {100*right/tot:5.1f}%")
    print(f"                any hand  : {100*anyhand/tot:5.1f}%")
    print(f"                both hands: {100*both/tot:5.1f}%")
    print(f"                body pose : {100*pose/tot:5.1f}%")
    print(f"                face      : {100*face/tot:5.1f}%")
    print(f"Samples where a hand is found in <50% of frames: {sum(x < 0.5 for x in per_sample)} / {len(pick)}")
    fps = tot / secs
    print(f"\nSpeed: {fps:.1f} frames/sec")
    est_frames_one_signer = np.mean(lengths) * len(samples)
    print(f"Estimated time, all frames, this signer : {est_frames_one_signer / fps / 3600:.1f} h")
    print(f"Estimated time, all frames, 3 signers   : {3 * est_frames_one_signer / fps / 3600:.1f} h")
    print(f"Estimated time, 30 frames/sample, 3 signers: {3 * 30 * len(samples) / fps / 3600:.1f} h")


if __name__ == "__main__":
    main()
