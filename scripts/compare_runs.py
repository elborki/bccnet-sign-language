r"""
compare_runs.py  —  paired comparison of two training configurations (read-only).

Signer-independent runs are paired by (model, seed, held-out signer): the same seed and fold, A vs B.
For each model it reports the mean paired difference B − A (in accuracy points), its standard deviation,
a 95% bootstrap confidence interval, and an two-sided sign-flip permutation p-value (exact up to 16 pairs, Monte Carlo above)
(no extra libraries needed). With 3 seeds x 3 signers there are 9 pairs per model.

Config labels are exactly the "Input" column printed by summarize_results.py, e.g.
  "center+flags"   "center+flags +cons1"   "center+flags +2views(no KL)"   "center+flags +bone:signer +cons1"

Usage:
  & $py .\scripts\compare_runs.py "center+flags" "center+flags +cons1"
  & $py .\scripts\compare_runs.py "center+flags +2views(no KL)" "center+flags +cons1"
"""
import sys
import json
import itertools
import importlib.util
from pathlib import Path

import numpy as np


def load_summary_module():
    p = Path(__file__).with_name("summarize_results.py")
    spec = importlib.util.spec_from_file_location("summarize_results", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    A, B = sys.argv[1], sys.argv[2]
    file = sys.argv[3] if len(sys.argv) > 3 else "results/results.jsonl"
    sm = load_summary_module()
    rows = [json.loads(l) for l in open(file, encoding="utf-8") if l.strip()]
    rows = [r for r in rows if not (r.get("cons", 0) > 0 and r.get("bone", "none") == "none"
                                    and not r.get("tempo", False) and r.get("v", 1) < 2)]   # same bug filter
    rows = [r for r in rows if r["mode"] == "si" and r.get("aug", False)]

    def table(label):
        t = {}
        for r in rows:
            if sm.inp(r) == label:
                t[(r["model"], r["seed"], r["test"])] = r["test_acc"]     # later duplicate overwrites earlier
        return t

    ta, tb = table(A), table(B)
    print(f"A = {A!r}\nB = {B!r}\n(paired by model, seed, held-out signer; numbers are B - A in accuracy points)\n")
    rng = np.random.RandomState(0)
    for model in sorted({k[0] for k in ta} | {k[0] for k in tb}):
        keys = sorted(k for k in ta if k[0] == model and k in tb)
        if not keys:
            print(f"{model:12s} no matching pairs")
            continue
        d = np.array([100 * (tb[k] - ta[k]) for k in keys])
        n = len(d)
        boots = [rng.choice(d, n, replace=True).mean() for _ in range(10000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        obs = abs(d.mean())
        if n <= 16:                                   # exact: all 2^n sign patterns
            flips = [abs((d * np.array(s)).mean()) >= obs - 1e-12 for s in itertools.product([1, -1], repeat=n)]
            p = np.mean(flips)
        else:                                         # Monte Carlo: 200,000 random sign patterns
            S = rng.choice([1.0, -1.0], size=(200000, n))
            p = (np.abs((S * d).mean(1)) >= obs - 1e-12).mean()
        wins = int((d > 0).sum())
        print(f"{model:12s} pairs={n}  mean diff {d.mean():+.2f}  sd {d.std(ddof=1) if n > 1 else 0:.2f}  "
              f"95% CI [{lo:+.2f}, {hi:+.2f}]  B better in {wins}/{n}  sign-flip p = {p:.4f}")
    print("\np < 0.05 with a CI excluding 0 = the difference is unlikely to be seed/fold noise.")


if __name__ == "__main__":
    main()
