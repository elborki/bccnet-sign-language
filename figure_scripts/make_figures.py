import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})

# ---------------- Figure 1: SI accuracy vs number of training signers (LSA64) ----------------
K = [2, 4, 9]
cnn_c, tr_c = [79.60, 88.57, 93.93], [77.66, 87.55, 94.04]
Kn = [2, 9]
cnn_n, tr_n = [73.25, 92.12], [65.81, 90.36]
fig, ax = plt.subplots(figsize=(4.6, 2.9))
ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.plot(K, cnn_c, "-o", color=BLUE, lw=2, ms=6, label="CNN, body-centred input")
ax.plot(K, tr_c, "-s", color=ORANGE, lw=2, ms=6, label="Transformer, body-centred input")
ax.plot(Kn, cnn_n, "--o", color=BLUE, lw=1.2, ms=5, mfc="white", label="CNN, raw image coordinates")
ax.plot(Kn, tr_n, "--s", color=ORANGE, lw=1.2, ms=5, mfc="white", label="Transformer, raw image coordinates")
for x, y in zip(K, cnn_c): ax.annotate(f"{y:.1f}", (x, y), xytext=(-4, 7), textcoords="offset points", fontsize=7, color=INK2, ha="right")
ax.annotate(f"{tr_n[0]:.1f}", (2, tr_n[0]), xytext=(6, -3), textcoords="offset points", fontsize=7, color=INK2)
ax.set_xticks(K); ax.set_xlabel("Number of training signers (K)")
ax.set_ylabel("Unseen-signer accuracy (%)"); ax.set_ylim(60, 100); ax.set_xlim(1.4, 9.6)
ax.legend(frameon=False, fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig("figures/signers_curve.pdf"); fig.savefig("figures/signers_curve.png", dpi=200)

# ---------------- Figure 2: paired effect sizes (forest plot) ----------------
rows = [  # label, cnn (mean, lo, hi), transformer (mean, lo, hi)
 ("LSA64 $K{=}2$: body-centred input",        (6.35, 4.41, 8.47),   (11.84, 9.60, 14.03)),
 ("LSA64 $K{=}9$: body-centred input",        (1.80, 0.78, 2.79),   (3.68, 2.55, 4.85)),
 ("KArSL: consistency (vs. baseline)",        (1.01, 0.24, 1.74),   (2.60, 1.35, 4.05)),
 ("KArSL: KL term (vs. two views, no KL)",    (1.35, 0.65, 2.08),   (1.40, 0.66, 2.12)),
 ("KArSL: + body-swap (vs. consistency)",     (0.29, -0.81, 1.33),  (-1.19, -2.26, -0.12)),
 ("LSA64 $K{=}2$: consistency",               (0.76, -0.43, 1.95),  (-0.33, -1.53, 0.89)),
 ("LSA64 $K{=}2$: KL term",                   (0.17, -1.15, 1.44),  (-0.86, -1.65, -0.11)),
 ("LSA64 $K{=}4$: consistency",               (0.67, -0.30, 1.60),  (0.73, -0.19, 1.66)),
 ("LSA64 $K{=}9$: consistency",               (0.33, -0.17, 0.83),  (0.28, -0.33, 0.92)),
]
fig, ax = plt.subplots(figsize=(6.3, 3.4))
n = len(rows)
for i, (lab, c, t) in enumerate(rows):
    y = n - 1 - i
    for (m, lo, hi), dy, col, mk in ((c, 0.17, BLUE, "o"), (t, -0.17, ORANGE, "s")):
        ax.plot([lo, hi], [y + dy, y + dy], color=col, lw=2, solid_capstyle="round")
        ax.plot(m, y + dy, mk, color=col, ms=6, mec="white", mew=1)
ax.axvline(0, color=INK2, lw=0.8)
ax.set_yticks(range(n)); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=8)
ax.set_xlabel("Paired difference in unseen-signer accuracy (points); mean, 95% CI")
ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.plot([], [], "o", color=BLUE, label="CNN"); ax.plot([], [], "s", color=ORANGE, label="Transformer")
ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig("figures/effects_forest.pdf"); fig.savefig("figures/effects_forest.png", dpi=200)
print("ok")
