"""All eight manuscript figures at 1000 dpi (TIFF, PNG) plus vector PDF.

Figures 1-3 reuse the drawing code of make_figs600.py (content unchanged except the
notes the reviewer asked for). Figures 4-8 are drawn from the replicate tables written by
analysis/replicate_statistics.py, so every number shown is a run mean where runs exist.

Usage:
    python analysis/make_figures_replicates.py RUNS_DIR results/tables figures [HE_SOURCE.png]

RUNS_DIR is the unpacked results/raw_runs.zip. HE_SOURCE.png is the image from which the two H&E panels of
Figure 2 are cropped; without it, Figure 2 is skipped.
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR, TABLES_DIR, OUT_DIR = sys.argv[1], sys.argv[2], sys.argv[3]
HE = sys.argv[4] if len(sys.argv) > 4 else None
SRC = open(os.path.join(HERE, "figure_base.py")).read().split("\n")
sys.argv = ["x", RUNS_DIR, OUT_DIR, HE or "none"]


def seg(a, b):
    return "\n".join(SRC[a - 1:b - 1])


head = seg(1, 149).replace("TARGET_DPI = 600", "TARGET_DPI = 1000")
head = head.replace('dpi=(TARGET_DPI, TARGET_DPI), optimize=True', 'dpi=(TARGET_DPI + 0.02, TARGET_DPI + 0.02), optimize=True')
assert "TARGET_DPI = 1000" in head and "TARGET_DPI + 0.02" in head
exec(head)

# ------------------------------------------------------------------ Figure 1 (design)
f1 = seg(149, 189).replace(
    '"Annotation-budget study (folds 0, 2, 4):\\n5, 10, 20 or 35 training cores, same\\nvalidation slide and recipe for both models"',
    '"Same folds, cores and scoring for every model.\\nFrozenSE-UNI trained 3 times; U-Net (ImageNet)\\nand both UNI ablations twice"')
assert "trained 3 times" in f1
exec(f1)

# ------------------------------------------------------------------ Figure 3 (architecture)
f3 = seg(189, 243).replace('save(fig, "Figure3")', '''ax.text(0.335, 0.305, "Only MobileSAM's TinyViT image encoder and neck\\nare used; SAM's prompt encoder and mask\\ndecoder are not part of FrozenSE.",
        fontsize=6.2, color="#7a3a0b", va="top", linespacing=1.35)
save(fig, "Figure3")''')
assert "prompt encoder and mask" in f3
exec(f3)

# ------------------------------------------------------------------ Figure 2 (data)
if HE and os.path.exists(HE):
    exec(seg(243, 269))

# ------------------------------------------------------------------ shared data for Figures 4-8
T = TABLES_DIR
MAIN = {r["model"]: r for r in csv.DictReader(open(f"{T}/replicate_main_results.csv"))}
SL = {}
for r in csv.DictReader(open(f"{T}/replicate_per_slide_dice.csv")):
    SL.setdefault(r["model"], {})[r["run"]] = [float(r[s]) for s in SLIDES]
PT = {(r["model_a"], r["model_b"]): r for r in csv.DictReader(open(f"{T}/replicate_paired_tests.csv"))}
ACC = {r["model"]: r for r in csv.DictReader(open(f"{T}/replicate_patch_accounting.csv"))}
SENS = {r["model"]: r for r in csv.DictReader(open(f"{T}/sensitivity_decoder_width_tversky.csv"))}

M = {"uni": "FrozenSE-UNI", "phikon": "FrozenSE-Phikon", "sam": "FrozenSE-SAM", "unet_pre": "U-Net (ImageNet)",
     "unet_scr": "U-Net (scratch)", "nnunet": "nnU-Net (2D)", "zero": "MobileSAM (zero-shot)",
     "uni_lin": "UNI + linear head", "uni_frz": "UNI, fully frozen encoder"}
C.update({"uni": "#A4243B", "phikon": "#D98E04", "nnunet": "#5C5C5C", "sam": C["final"], "zero": C["zeroshot"],
          "uni_lin": "#D4A5AE", "uni_frz": "#E07A5F"})
MK = {"uni": "o", "phikon": "s", "sam": "D", "unet_pre": "^", "unet_scr": "v", "nnunet": "X", "zero": "P",
      "uni_lin": "D", "uni_frz": "s"}


def dice(k):
    r = MAIN[M[k]]
    return float(r["dice_pct"]), float(r["dice_ci_low"]), float(r["dice_ci_high"])


def runs(k):
    return json.loads(MAIN[M[k]]["run_dice_pct"])


def slide_mean(k):
    return np.array(SL[M[k]]["mean"])


def slide_runs(k):
    return np.array([v for run, v in SL[M[k]].items() if run != "mean"])


def per_core_mean(exps):
    out = []
    for e in exps:
        d = {}
        for f in sorted(os.listdir(os.path.join(RUNS_DIR, e))):
            p = os.path.join(RUNS_DIR, e, f, "fold_result.json")
            if os.path.exists(p):
                for c in json.load(open(p))["result"]["cores"]:
                    d[c["core_id"]] = c["dice"] * 100
        out.append(d)
    return {k: float(np.mean([d[k] for d in out])) for k in out[0]}


def fmt_p(p):
    p = float(p)
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.01 else f"p = {p:.2f}"


# ------------------------------------------------------------------ Figure 4: main results
order = ["uni", "phikon", "unet_pre", "unet_scr", "sam", "nnunet", "zero"]
fig = plt.figure(figsize=(7.2, 3.15))
gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.3, 1.0], wspace=0.5)
a = fig.add_subplot(gs[0, 0])
for i, k in enumerate(order):
    m, lo, hi = dice(k); y = len(order) - 1 - i
    a.plot([lo, hi], [y, y], color=C[k], lw=2, solid_capstyle="round")
    a.plot(m, y, MK[k], ms=6.5, color=C[k], mec="white", mew=1.1, zorder=3)
    rr = runs(k)
    if len(rr) > 1:
        a.scatter(rr, [y - 0.3] * len(rr), s=11, marker="|", color=C[k], linewidths=1.1, zorder=3)
    a.text(hi + 0.8, y, f"{m:.1f}", va="center", fontsize=7, fontweight="bold" if k == "uni" else "normal")
a.set_yticks(range(len(order)))
a.set_yticklabels([M[k].replace(" (", "\n(") for k in order][::-1], fontsize=6.6)
a.set_xlim(46, 80); a.set_ylim(-0.7, len(order) - 0.4); a.set_xlabel("Dice (%), 193 cores")
a.text(46.6, -0.62, "ticks below a bar: single runs", fontsize=5.6, color=MUTED, va="bottom")
a.set_title("(a) Pooled Dice, 95% CI", fontsize=8); a.grid(axis="x"); a.set_axisbelow(True)

a = fig.add_subplot(gs[0, 1]); xs = np.arange(6); handles = []
shown = ["uni", "phikon", "sam", "unet_pre", "nnunet"]
ur = slide_runs("uni")
a.fill_between(xs, ur.min(0), ur.max(0), color=C["uni"], alpha=0.13, lw=0, zorder=1)
for k in shown:
    v = slide_mean(k)
    h, = a.plot(xs, v, "-", marker=MK[k], color=C[k], lw=2.0 if k == "uni" else 1.3, ms=4.6, mec="white", mew=0.8,
                label=M[k], zorder=4 if k == "uni" else 2)
    handles.append(h)
g7 = slide_mean("uni")[5] - slide_mean("unet_pre")[5]
a.annotate(f"slide 7: +{g7:.1f} pp\n(band: range of 3 runs)", xy=(5, slide_mean("uni")[5]), xytext=(1.55, 33.2),
           fontsize=6.2, color=C["uni"], arrowprops=dict(arrowstyle="-", color=C["uni"], lw=0.7))
a.set_xticks(xs); a.set_xticklabels(["1", "2", "3", "5", "6", "7"]); a.set_xlabel("Held-out test slide")
a.set_ylabel("Dice (%)"); a.set_ylim(30, 85); a.grid(axis="y"); a.set_axisbelow(True)
a.set_title("(b) Dice by held-out slide", fontsize=8)

a = fig.add_subplot(gs[0, 2])
A = per_core_mean(["pfm_uni", "r2_pergrade_uni", "r3_uni_run3"])
B = per_core_mean(["baseline_unet_pretrained_r2", "r2_pergrade_unet"])
ids = sorted(A)
x = np.array([B[i] for i in ids]); y = np.array([A[i] for i in ids])
s7 = np.array([i.startswith("slide007") for i in ids])
a.plot([0, 100], [0, 100], color="#9b9b9b", lw=0.8, ls="--", zorder=1)
a.scatter(x[~s7], y[~s7], s=9, color=C["uni"], alpha=0.5, edgecolors="none", zorder=2, label="Other slides")
a.scatter(x[s7], y[s7], s=13, facecolors="none", edgecolors=INK, linewidths=0.7, zorder=3, label="Slide 7")
pf = PT[(M["uni"], M["unet_pre"])]
a.text(98, 3, f"mean +{float(pf['mean_diff_pp']):.1f} pp\n(95% CI {float(pf['ci_low_pp']):.1f} to "
              f"{float(pf['ci_high_pp']):.1f})\nmedian {float(pf['median_diff_pp']):+.1f} pp\nWilcoxon {fmt_p(pf['p_holm'])}".replace("-", "−"),
       fontsize=5.9, va="bottom", ha="right", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.2))
a.set_xlim(0, 100); a.set_ylim(0, 100); a.set_aspect("equal")
a.set_xlabel("U-Net (ImageNet), Dice %"); a.set_ylabel("FrozenSE-UNI, Dice %")
a.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, fontsize=6.2,
         handletextpad=0.2, borderpad=0.2)
a.set_title("(c) Paired per-core Dice (run means)", fontsize=8); a.grid(True); a.set_axisbelow(True)
fig.legend(handles=handles, labels=[M[k] for k in shown], loc="lower center", ncol=5, frameon=False, fontsize=7,
           bbox_to_anchor=(0.5, -0.11), handlelength=1.8, columnspacing=1.2)
save(fig, "Figure4")

# ------------------------------------------------------------------ Figure 5: development, ablations, sensitivity
fig = plt.figure(figsize=(7.2, 3.55))
gs = fig.add_gridspec(1, 2, width_ratios=[0.8, 1.6], wspace=0.72)
a = fig.add_subplot(gs[0, 0])
steps = [("Original\ndesign", "original"), ("+ skip\nconnections", "skip"), ("+ stage-4\nfine-tuning", "final")]
vm = facts["val_mean"]
tm = {k: float(load_cv(RUN[k])["pooled_dice"]) for k in ("original", "skip", "final")}
xs = np.arange(3)
a.plot(xs, [vm[k] * 100 for _, k in steps], "-o", color="#2F5597", lw=1.6, ms=5, mec="white", label="Validation (used to select)")
a.plot(xs, [tm[k] * 100 for _, k in steps], "-s", color=C["final"], lw=1.6, ms=5, mec="white", label="Test (reported only)")
for x0, (_, k) in zip(xs, steps):
    a.text(x0, vm[k] * 100 - 0.3, f"{vm[k]*100:.1f}", ha="center", va="top", fontsize=6.5)
    a.text(x0, tm[k] * 100 + 0.3, f"{tm[k]*100:.1f}", ha="center", va="bottom", fontsize=6.5)
a.set_xticks(xs); a.set_xticklabels([s for s, _ in steps], fontsize=6.6); a.set_xlim(-0.35, 2.35)
a.set_ylabel("Dice (%)"); a.set_ylim(60.5, 67.5); a.grid(axis="y"); a.set_axisbelow(True)
a.legend(loc="upper left", frameon=False, fontsize=6.3)
a.set_title("(a) Development, 6 folds", fontsize=8)

a = fig.add_subplot(gs[0, 1])
rows = [("Decoder", None, None, None),
        ("SE blocks removed", pairs["seoff_vs_final"], "0.30", None),
        ("Auxiliary SDF head added", pairs["auxsdf_vs_final"], "< 0.001", None),
        ("Decoder at half width (0.48 M)", "Decoder at half width (0.48 M)", None, "s"),
        ("Decoder at double width (4.83 M)", "Decoder at double width (4.83 M)", None, "s"),
        ("Loss", None, None, None),
        ("Focal Tversky loss", pairs["ftl_vs_final"], "< 0.001", None),
        ("Soft Dice loss", pairs["dice_vs_final"], "0.002", None),
        ("Tversky α = 0.5, β = 0.5", "Tversky alpha 0.5, beta 0.5", None, "s"),
        ("Tversky α = 0.6, β = 0.4", "Tversky alpha 0.6, beta 0.4", None, "s"),
        ("Tversky α = 0.3, β = 0.7", "Tversky alpha 0.3, beta 0.7", None, "s")]
n = len(rows); labels = []
for i, (t, src, ph, kind) in enumerate(rows):
    y = n - 1 - i
    if src is None:
        a.text(-3.02, y, t, fontsize=6.8, fontweight="bold", va="center", ha="left", color=INK)
        a.axhline(y + 0.5, color="#d0d0d0", lw=0.6) if i else None
        labels.append("")
        continue
    if kind == "s":
        r = SENS[src]; m, lo, hi = float(r["mean_diff_pp"]), float(r["ci_low_pp"]), float(r["ci_high_pp"])
        ph = "< 0.001" if float(r["p_holm"]) < 0.001 else f"{float(r['p_holm']):.3f}"
    else:
        m, lo, hi = src["mean_diff"] * 100, src["ci"][0] * 100, src["ci"][1] * 100
    col = "#2F5597" if m > 0 else ("#A4243B" if kind == "s" else "#7f7f7f")
    a.plot([lo, hi], [y, y], color=col, lw=2, solid_capstyle="round")
    a.plot(m, y, "o" if kind is None else "D", ms=5.6, color=col, mec="white", mew=1.0, zorder=3)
    a.text(1.75, y, f"{m:+.2f} ({lo:+.2f} to {hi:+.2f})", va="center", fontsize=6.3)
    a.text(3.65, y, ph, va="center", fontsize=6.3, ha="right")
    labels.append(t)
a.text(1.75, n - 0.35, "Mean (95% CI)", fontsize=6.3, fontweight="bold", va="center")
a.text(3.65, n - 0.35, "Holm p", fontsize=6.3, fontweight="bold", va="center", ha="right")
a.axvline(0, color="#7f7f7f", lw=0.8)
a.set_yticks(range(n)); a.set_yticklabels(labels[::-1], fontsize=6.5)
a.tick_params(axis="y", length=0)
a.set_xlabel("Change in Dice vs FrozenSE-SAM (pp), 108 cores")
a.set_xlim(-3.05, 1.5); a.set_ylim(-0.6, n - 0.05); a.grid(axis="x"); a.set_axisbelow(True)
a.set_title("(b) One-change ablations and sensitivity, folds 0, 2, 4", fontsize=8)
fig.text(0.5, -0.035, "Circles: original ablations (Holm over the four). Diamonds: added in this revision "
                     "(Holm within the two widths and within the three Tversky weightings).", fontsize=6.0,
         color=MUTED, ha="center", va="top")
save(fig, "Figure5")

# ------------------------------------------------------------------ Figure 6: FrozenSE components on UNI
K = [("uni", "FrozenSE-UNI\n(decoder + fine-tuned tail)"),
     ("uni_frz", "Fully frozen encoder\n(no fine-tuning)"),
     ("uni_lin", "Linear head\n(no FrozenSE decoder)"),
     ("unet_pre", "U-Net (ImageNet)\nreference")]
fig = plt.figure(figsize=(7.2, 2.95)); gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.3, 1.05], wspace=0.62)
a = fig.add_subplot(gs[0, 0])
for i, (k, lab) in enumerate(K):
    d, lo, hi = dice(k); y = len(K) - 1 - i
    a.plot([lo, hi], [y, y], color=C[k], lw=2, solid_capstyle="round")
    a.plot(d, y, MK[k], ms=6.5, color=C[k], mec="white", mew=1.1, zorder=3)
    a.scatter(runs(k), [y - 0.27] * len(runs(k)), s=11, marker="|", color=C[k], linewidths=1.1, zorder=3)
    a.text(hi + 0.5, y, f"{d:.1f}", va="center", fontsize=7, fontweight="bold" if i == 0 else "normal")
for k, y in (("uni_lin", 1), ("uni_frz", 2)):
    p = PT[(M["uni"], M[k])]
    a.text(59.4, y - 0.47, f"−{float(p['mean_diff_pp']):.1f} pp, {fmt_p(p['p_holm'])}", fontsize=5.9, color="#5a5a5a")
a.set_yticks(range(len(K))); a.set_yticklabels([lab for _, lab in K][::-1], fontsize=6.2)
a.set_xlim(59, 78); a.set_ylim(-0.7, len(K) - 0.4); a.set_xlabel("Dice (%), 193 cores")
a.set_title("(a) Pooled Dice, 95% CI", fontsize=8); a.grid(axis="x"); a.set_axisbelow(True)

a = fig.add_subplot(gs[0, 1]); xs = np.arange(6); hs = []
a.fill_between(xs, ur.min(0), ur.max(0), color=C["uni"], alpha=0.13, lw=0, zorder=1)
for i, (k, lab) in enumerate(K):
    v = slide_mean(k)
    h, = a.plot(xs, v, marker=MK[k], color=C[k], lw=2.0 if i == 0 else 1.2, ms=4.6, mec="white", mew=0.8,
                zorder=4 - i, ls="-" if i < 3 else "--")
    hs.append(h)
a.annotate(f"slide 7: {slide_mean('uni')[5]:.1f} with both components,\n"
           f"{slide_mean('uni_frz')[5]:.1f} and {slide_mean('uni_lin')[5]:.1f} without one",
           xy=(5, slide_mean("uni")[5]), xytext=(0.15, 35.5), fontsize=6.0, color=C["uni"],
           arrowprops=dict(arrowstyle="-", color=C["uni"], lw=0.7))
a.set_xticks(xs); a.set_xticklabels(["1", "2", "3", "5", "6", "7"]); a.set_xlabel("Held-out test slide")
a.set_ylabel("Dice (%)"); a.set_ylim(30, 85); a.grid(axis="y"); a.set_axisbelow(True)
a.set_title("(b) Dice by held-out slide (run means)", fontsize=8)

a = fig.add_subplot(gs[0, 2]); yy = np.arange(len(K))[::-1]
for i, (k, lab) in enumerate(K):
    v = float(ACC[M[k]]["tumour_free_correctly_empty_pct"])
    a.barh(yy[i], v, color=C[k], height=0.62)
    a.text(v + 1, yy[i], f"{v:.1f}%", va="center", fontsize=6.6, fontweight="bold" if i == 0 else "normal")
a.set_yticks(yy); a.set_yticklabels(["FrozenSE-UNI", "Fully frozen", "Linear head", "U-Net"], fontsize=6.2)
a.set_xlim(0, 62); a.set_xlabel("Tumour-free patches left empty (%)")
a.set_title("(c) Specificity on tumour-\nfree test patches (run means)", fontsize=8)
a.grid(axis="x"); a.set_axisbelow(True)
fig.legend(handles=hs, labels=[lab.replace("\n", " ") for _, lab in K], loc="lower center", ncol=2, frameon=False,
           fontsize=6.6, bbox_to_anchor=(0.5, -0.2), handlelength=1.8, columnspacing=1.5)
save(fig, "Figure6")

# ------------------------------------------------------------------ Figure 7: five annotated cores
rows = list(csv.DictReader(open(os.path.join(RUNS_DIR, "lowdata_by_draw.csv"))))
d5 = {"sam": [float(r["frozense_dice"]) * 100 for r in rows], "unet_pre": [float(r["unet_dice"]) * 100 for r in rows]}
d35 = {"sam": dice("sam")[0], "unet_pre": dice("unet_pre")[0]}


def fold5(tag):
    v = [json.load(open(os.path.join(RUNS_DIR, f"lowdata5_{tag}_d{dr}", "cv_result.json")))["fold_dice"] for dr in (42, 1042, 2042)]
    return np.mean(v, axis=0) * 100


f5 = {"sam": fold5("frozense"), "unet_pre": fold5("unet")}
fig = plt.figure(figsize=(7.2, 2.6)); gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.35], wspace=0.3)
a = fig.add_subplot(gs[0, 0])
for k, off in (("sam", -0.07), ("unet_pre", 0.07)):
    m5 = np.mean(d5[k])
    a.plot([0 + off, 1 + off], [d35[k], m5], "-", color=C[k], lw=1.6)
    a.plot(0 + off, d35[k], MK[k], ms=6.5, color=C[k], mec="white", mew=1.1, label=M[k])
    a.plot(1 + off, m5, MK[k], ms=6.5, color=C[k], mec="white", mew=1.1)
    a.scatter([1 + off + 0.09] * 3, d5[k], s=10, color=C[k], alpha=0.45, edgecolors="none")
    a.text(0 + off - 0.07, d35[k], f"{d35[k]:.1f}", ha="right", va="center", fontsize=6.8)
    a.text(1 + off + 0.17, m5, f"{m5:.1f}  ({m5 / d35[k] * 100:.1f}% kept)", ha="left", va="center", fontsize=6.8)
a.set_xticks([0, 1]); a.set_xticklabels(["35 cores", "5 cores\n(3 draws)"]); a.set_xlabel("Annotated training cores")
a.set_xlim(-0.45, 2.15); a.set_ylim(60, 70); a.set_ylabel("Test Dice (%), 193 cores"); a.grid(axis="y")
a.set_axisbelow(True); a.legend(loc="lower left", frameon=False, fontsize=6.6)
a.set_title("(a) Seven-fold cut in annotation", fontsize=8)
a = fig.add_subplot(gs[0, 1]); xs = np.arange(6); w = 0.36
v35 = slide_mean("sam")
a.bar(xs - w / 2, v35, w, color=C["sam"], edgecolor="white", linewidth=1, label="FrozenSE-SAM, 35 cores")
a.bar(xs + w / 2, f5["sam"], w, color="#E9B48F", edgecolor="white", linewidth=1,
      label="FrozenSE-SAM, 5 cores (mean of 3 draws)")
for x0, u, v in zip(xs, v35, f5["sam"]):
    a.text(x0 - w / 2, u + 0.8, f"{u:.0f}", ha="center", fontsize=6.3)
    a.text(x0 + w / 2, v + 0.8, f"{v:.0f}", ha="center", fontsize=6.3)
a.set_xticks(xs); a.set_xticklabels(["1", "2", "3", "5", "6", "7"]); a.set_xlabel("Held-out test slide")
a.set_ylabel("Dice (%)"); a.set_ylim(0, 100); a.grid(axis="y"); a.set_axisbelow(True)
a.legend(loc="upper right", frameon=False, fontsize=6.4, ncol=1); a.set_title("(b) Dice by held-out slide", fontsize=8)
save(fig, "Figure7")

# ------------------------------------------------------------------ Figure 8: cost
eff = {"sam": (4.59, 7.19, 112.1, 76.1), "phikon": (16.23, 87.85, 131.7, 47.1), "uni": (27.37, 305.52, 316.4, 97.9),
       "unet_pre": (24.44, 24.44, 38.7, 41.1), "unet_scr": (24.44, 24.44, 39.2, 43.8), "nnunet": (46.33, 46.33, None, 170.7)}
fig = plt.figure(figsize=(7.2, 2.55)); gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1], wspace=0.2)
a = fig.add_subplot(gs[0, 0])
lab = {"sam": (1.5, 0, "left"), "phikon": (-1.5, 0, "right"), "uni": (-1.5, 0, "right"), "unet_pre": (0, -0.75, "center"),
       "unet_scr": (0, -0.75, "center"), "nnunet": (-1.5, 0, "right")}
for k in ("sam", "phikon", "uni", "unet_pre", "unet_scr", "nnunet"):
    dv, lo, hi = dice(k)
    if k == "uni":
        a.plot([eff[k][0]] * 2, [min(runs(k)), max(runs(k))], color=C[k], lw=1.0, alpha=0.6)
    a.plot(eff[k][0], dv, MK[k], ms=7, color=C[k], mec="white", mew=1.1)
    dx, dy, ha = lab[k]
    if k == "unet_scr":
        continue
    t = "U-Nets" if k == "unet_pre" else M[k]
    a.text(eff[k][0] + (1.5 if k == "unet_pre" else dx), dv + (-0.35 if k == "unet_pre" else dy), t, fontsize=6.4,
           va="center", ha=("left" if k == "unet_pre" else ha))
a.text(27.37 - 1.5, max(runs("uni")) + 0.05, "range of 3 runs", fontsize=5.6, color=MUTED, ha="right", va="center")
a.set_xlabel("Trainable parameters (millions)"); a.set_ylabel("Dice (%), 193 cores"); a.set_xlim(0, 50)
a.set_ylim(61.5, 73); a.grid(True); a.set_axisbelow(True); a.set_title("(a) Accuracy vs trainable size", fontsize=8)
for j, (idx, t, unit, ks, xmax) in enumerate(((2, "(b) Inference latency", "ms per 512 × 512 patch",
                                               ["sam", "phikon", "uni", "unet_pre"], 380),
                                              (3, "(c) Training time", "minutes per fold",
                                               ["sam", "phikon", "uni", "unet_pre", "nnunet"], 205))):
    a = fig.add_subplot(gs[0, 1 + j]); ys = np.arange(len(ks))[::-1]; vals = [eff[k][idx] for k in ks]
    a.barh(ys, vals, height=0.6, color=[C[k] for k in ks], edgecolor="white", linewidth=1)
    for y0, v in zip(ys, vals):
        a.text(v + xmax * 0.02, y0, f"{v:.0f}", va="center", fontsize=6.6)
    a.set_yticks(ys); a.set_yticklabels([M[k].replace(" (2D)", "") for k in ks], fontsize=6.4)
    a.set_xlim(0, xmax); a.set_xlabel(unit, fontsize=7); a.grid(axis="x"); a.set_axisbelow(True); a.set_title(t, fontsize=8)
fig.subplots_adjust(wspace=0.2); axs = fig.axes
p1, p2 = axs[1].get_position(), axs[2].get_position()
axs[1].set_position([p1.x0 + 0.075, p1.y0, p1.width - 0.045, p1.height])
axs[2].set_position([p2.x0 + 0.105, p2.y0, p2.width - 0.045, p2.height])
save(fig, "Figure8")
print("done")
