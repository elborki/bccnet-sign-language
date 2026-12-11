r"""
summarize_results.py  —  turns results/results.jsonl into tables (read-only).

  SD table : mean ± std of test accuracy over seeds, per model / aug / signer set
  SI table : per held-out signer (mean over seeds), average over signers, worst signer,
             and the std of the 3-signer average across seeds

Usage:
  & $py .\scripts\summarize_results.py              (prints tables)
  & $py .\scripts\summarize_results.py --md out.md  (also writes them to a markdown file)
"""
import json
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np


def fmt(v):
    return f"{100 * np.mean(v):.2f} ± {100 * np.std(v):.2f} (n={len(v)})" if len(v) > 1 else f"{100 * v[0]:.2f} (n=1)"


def inp(r):
    """input variant of a run; runs logged before these options existed count as raw input, no flags."""
    p = r.get("parts", "all")
    t = r.get("norm", "none") + ("+flags" if r.get("flags", False) else "") + ("" if p == "all" else f" [{p}]")
    if r.get("bone", "none") != "none":
        t += f" +bone:{r['bone']}"
    if r.get("tempo", False):
        t += " +tempo"
    if r.get("n_train_signers", 0):
        t += f" K={r['n_train_signers']}"
    if r.get("cons", 0):
        t += f" +cons{r['cons']:g}"
    elif r.get("twoview", False):
        t += " +2views(no KL)"
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="results/results.jsonl")
    ap.add_argument("--md", default="")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.file, encoding="utf-8") if l.strip()]
    # runs logged as "--cons" without --bone/--tempo before the 2026-11-15 fix (no "v" field) were actually trained
    # WITHOUT consistency (bug), i.e. they are baseline re-runs -> excluded from the tables (file left untouched)
    bad = [r for r in rows if r.get("cons", 0) > 0 and r.get("bone", "none") == "none"
           and not r.get("tempo", False) and r.get("v", 1) < 2]
    rows = [r for r in rows if r not in bad]
    lines = []

    sd = defaultdict(list)
    for r in rows:
        if r["mode"] == "sd":
            sd[(",".join(r["signers"]), r["model"], r["aug"], inp(r))].append(r["test_acc"])
    lines += ["## Signer-dependent (official train/test split)", "",
              "| Signers | Model | Aug | Input | Test acc % (mean ± std over seeds) |", "|---|---|---|---|---|"]
    for (sg, m, aug, ip), v in sorted(sd.items()):
        lines.append(f"| {sg} | {m} | {'yes' if aug else 'no'} | {ip} | {fmt(v)} |")

    si = defaultdict(lambda: defaultdict(dict))        # (model, aug) -> seed -> test signer -> acc
    for r in rows:
        if r["mode"] == "si":
            si[(r["model"], r["aug"], inp(r))][r["seed"]][r["test"]] = r["test_acc"]
    signers = sorted({r["test"] for r in rows if r["mode"] == "si"})
    lines += ["", "## Signer-independent (leave-one-signer-out)", "",
              "| Model | Aug | Input | " + " | ".join(f"Test signer {s}" for s in signers)
              + " | Avg | Worst signer | Avg std over seeds | Seeds complete |",
              "|---|---|---|" + "---|" * len(signers) + "---|---|---|---|"]
    for (m, aug, ip), by_seed in sorted(si.items()):
        per_signer = {s: [by_seed[sd_][s] for sd_ in by_seed if s in by_seed[sd_]] for s in signers}
        cells = [f"{100 * np.mean(v):.2f}" + (f" ± {100 * np.std(v):.2f}" if len(v) > 1 else "") if v else "—"
                 for v in per_signer.values()]
        complete = [sd_ for sd_ in by_seed if all(s in by_seed[sd_] for s in signers)]
        avgs = [np.mean([by_seed[sd_][s] for s in signers]) for sd_ in complete]
        means = [np.mean(v) for v in per_signer.values() if v]
        avg = f"{100 * np.mean(avgs):.2f}" if avgs else "—"
        worst = f"{100 * min(means):.2f}" if means else "—"
        std = f"{100 * np.std(avgs):.2f}" if len(avgs) > 1 else "—"
        lines.append(f"| {m} | {'yes' if aug else 'no'} | {ip} | " + " | ".join(cells)
                     + f" | {avg} | {worst} | {std} | {len(complete)} |")

    lines += ["", "Reference (Alyami et al. 2024, Transformer, hand+face, with aug): "
              "SI 75.3 / 59.4 / 70.0, avg 68.2; SD 99.74"]
    if bad:
        lines.append(f"Note: {len(bad)} invalid '--cons without intervention' runs from before the 2026-11-15 fix were ignored.")
    text = "\n".join(lines)
    print(text)
    if a.md:
        Path(a.md).write_text(text, encoding="utf-8")
        print(f"\nWritten to {a.md}")


if __name__ == "__main__":
    main()
