"""
Final statistics with repeated training runs.

FrozenSE-UNI was trained three times per fold, the ImageNet U-Net and the two
UNI component ablations twice, every other model once. Each core's score is the
mean over a model's runs; pooled values are means over the 193 test cores with
a percentile bootstrap 95% CI (2,000 resamples of cores); run-to-run spread is
the SD of the per-run pooled Dice. Models are compared on run-averaged per-core
Dice with two-sided Wilcoxon signed-rank tests, Holm-corrected within families.

Usage:  python analysis/replicate_statistics.py RUNS_DIR OUT_DIR
RUNS_DIR holds one folder per run (as written by the notebooks).
"""
import json
import os
import sys

import numpy as np
from scipy import stats

RUNS = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join("results", "tables")
os.makedirs(OUT, exist_ok=True)
SLIDES = ["slide001", "slide002", "slide003", "slide005", "slide006", "slide007"]

MODELS = {  # key: (display name, [run folders])
    "uni": ("FrozenSE-UNI", ["pfm_uni", "r2_pergrade_uni", "r3_uni_run3"]),
    "phikon": ("FrozenSE-Phikon", ["pfm_phikon"]),
    "sam": ("FrozenSE-SAM", ["improved_skip_partial"]),
    "unet_pre": ("U-Net (ImageNet)", ["baseline_unet_pretrained_r2", "r2_pergrade_unet"]),
    "unet_scr": ("U-Net (scratch)", ["baseline_unet_scratch_r2"]),
    "nnunet": ("nnU-Net (2D)", ["nnunet_2d"]),
    "zero": ("MobileSAM (zero-shot)", ["baseline_mobilesam_native"]),
    "uni_lin": ("UNI + linear head", ["pfm_uni_linear_head", "r3_uni_linear_run2"]),
    "uni_frz": ("UNI, fully frozen encoder", ["pfm_uni_fully_frozen", "r3_uni_frozen_run2"]),
}
SUBSET = {  # MobileSAM sensitivity runs on folds 0, 2 and 4, compared with FrozenSE-SAM
    "dec_half": ("Decoder at half width (0.48 M)", "r2_decoder_half"),
    "dec_double": ("Decoder at double width (4.83 M)", "r2_decoder_double"),
    "tv_55": ("Tversky alpha 0.5, beta 0.5", "r2_tversky_a0.5_b0.5"),
    "tv_64": ("Tversky alpha 0.6, beta 0.4", "r2_tversky_a0.6_b0.4"),
    "tv_37": ("Tversky alpha 0.3, beta 0.7", "r2_tversky_a0.3_b0.7"),
}


def load_run(folder, folds=range(6)):
    out = []
    for k in folds:
        p = os.path.join(RUNS, folder, f"fold{k}")
        f = os.path.join(p, "result.json") if folder == "nnunet_2d" else os.path.join(p, "fold_result.json")
        d = json.load(open(f))
        pg = os.path.join(p, "per_grade.json")
        out.append((k, d, json.load(open(pg)) if os.path.exists(pg) else None))
    return out


def boot(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    m = rng.choice(x, size=(n, x.size), replace=True).mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def summarise(folders, folds=range(6)):
    runs = []
    for folder in folders:
        cores, tumour, cases, val, pg = {}, {}, {}, [], {}
        for k, d, g in load_run(folder, folds):
            r = d["result"]
            if "history" in d:
                val.append(d["history"].get("best_val_score"))
            for c in r["cores"]:
                cores[c["core_id"]] = c
            for p in r["patches"]:
                cases[p["case"]] = cases.get(p["case"], 0) + 1
                if p["case"] in ("both_present", "gt_not_pred_empty"):
                    tumour.setdefault(p["core_id"], []).append(p["dice"])
            if g:
                for cid, rec in g.items():
                    pg[cid] = rec
        runs.append({"cores": cores, "tumour": {i: float(np.mean(v)) for i, v in tumour.items()},
                     "cases": cases, "val": val, "pg": pg})
    ids = sorted(runs[0]["cores"])
    assert all(sorted(r["cores"]) == ids for r in runs)

    def avg(field, scale=1.0):
        out = {}
        for i in ids:
            v = [r["cores"][i].get(field) for r in runs]
            v = [x for x in v if x is not None and not np.isnan(x)]
            if v:
                out[i] = float(np.mean(v)) * scale
        return out
    tum_ids = sorted(set.intersection(*[set(r["tumour"]) for r in runs]))
    return {
        "ids": ids, "n_runs": len(runs),
        "dice": avg("dice"), "iou": avg("iou"), "hd95": avg("hd95_mm", 1000), "asd": avg("asd_mm", 1000),
        "run_dice": [float(np.mean([r["cores"][i]["dice"] for i in ids])) for r in runs],
        "run_slide": [{s: float(np.mean([r["cores"][i]["dice"] for i in ids if i.startswith(s)])) for s in SLIDES
                       if any(i.startswith(s) for i in ids)} for r in runs],
        "tumour": {i: float(np.mean([r["tumour"][i] for r in runs])) for i in tum_ids},
        "cases": {c: float(np.mean([r["cases"].get(c, 0) for r in runs])) for c in
                  ("both_present", "gt_not_pred_empty", "both_empty", "gt_empty_pred_not")},
        "val": [float(np.mean([v for v in r["val"] if v is not None])) for r in runs if r["val"]],
        "pg_runs": [r["pg"] for r in runs if r["pg"]],
    }


D = {k: summarise(v[1]) for k, v in MODELS.items()}
IDS = D["sam"]["ids"]
assert all(D[k]["ids"] == IDS for k in D)


def vec(key, field="dice", ids=None):
    ids = ids or IDS
    return np.array([D[key][field][i] for i in ids])


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj


def pair(x, y):
    d = np.asarray(x) - np.asarray(y)
    lo, hi = boot(d)
    return {"n_cores": int(d.size), "mean_diff_pp": 100 * d.mean(), "ci_low_pp": 100 * lo, "ci_high_pp": 100 * hi,
            "median_diff_pp": 100 * float(np.median(d)), "p_wilcoxon": float(stats.wilcoxon(x, y).pvalue),
            "cores_a_better": int((d > 0).sum())}


# ---------------------------------------------------------------- main table
main = []
for k, (name, folders) in MODELS.items():
    v = D[k]
    dice = vec(k); lo, hi = boot(dice)
    sl = [float(np.mean([D[k]["dice"][i] for i in IDS if i.startswith(s)])) for s in SLIDES]
    row = {"model": name, "runs": v["n_runs"], "dice_pct": 100 * dice.mean(), "dice_ci_low": 100 * lo,
           "dice_ci_high": 100 * hi, "run_dice_pct": [100 * x for x in v["run_dice"]],
           "run_sd_pp": 100 * float(np.std(v["run_dice"], ddof=1)) if v["n_runs"] > 1 else None,
           "run_min_pct": 100 * min(v["run_dice"]), "run_max_pct": 100 * max(v["run_dice"]),
           "slide_mean_pct": 100 * float(np.mean(sl)), "slide_sd_pp": 100 * float(np.std(sl, ddof=1)),
           "val_dice_pct": 100 * float(np.mean(v["val"])) if v["val"] else None}
    for f, s in (("iou", 100), ("hd95", 1), ("asd", 1)):
        x = np.array([D[k][f][i] for i in IDS if i in D[k][f]]) * s
        row[f] = float(x.mean()); row[f + "_ci"] = [s2 for s2 in boot(x)]
    main.append(row)

families = {
    "FrozenSE-UNI vs baselines": [("uni", "unet_pre"), ("uni", "unet_scr"), ("uni", "nnunet")],
    "FrozenSE-Phikon vs baselines": [("phikon", "unet_pre"), ("phikon", "unet_scr"), ("phikon", "nnunet")],
    "FrozenSE-SAM vs baselines": [("sam", "unet_pre"), ("sam", "unet_scr"), ("sam", "nnunet")],
    "between encoders": [("uni", "phikon"), ("uni", "sam"), ("phikon", "sam")],
    "FrozenSE components on UNI": [("uni", "uni_lin"), ("uni", "uni_frz")],
}
tests = []
for fam, pairs in families.items():
    rows = [dict(pair(vec(a), vec(b)), family=fam, model_a=MODELS[a][0], model_b=MODELS[b][0]) for a, b in pairs]
    for r, p in zip(rows, holm([r["p_wilcoxon"] for r in rows])):
        r["p_holm"] = float(p)
    tests += rows
for a, b in (("unet_scr", "unet_pre"), ("nnunet", "unet_pre"), ("zero", "unet_pre"), ("sam", "zero"),
             ("uni_lin", "unet_pre"), ("uni_frz", "unet_pre"), ("uni_frz", "uni_lin")):
    tests.append(dict(pair(vec(a), vec(b)), family="descriptive", model_a=MODELS[a][0], model_b=MODELS[b][0],
                      p_holm=None))

# per-slide and run-level detail
slides = []
for k, (name, _) in MODELS.items():
    for r, rs in enumerate(D[k]["run_slide"]):
        slides.append({"model": name, "run": r + 1, **{s: 100 * rs[s] for s in SLIDES}})
    slides.append({"model": name, "run": "mean", **{s: 100 * float(np.mean([D[k]["dice"][i] for i in IDS
                   if i.startswith(s)])) for s in SLIDES}})
# UNI against U-Net away from slide007, and slide-level win counts per run
non7 = [i for i in IDS if not i.startswith("slide007")]
s7 = [i for i in IDS if i.startswith("slide007")]
extra = {
    "uni_vs_unet_excl_slide007": pair(vec("uni", ids=non7), vec("unet_pre", ids=non7)),
    "uni_vs_unet_slide007": pair(vec("uni", ids=s7), vec("unet_pre", ids=s7)),
    "uni_minus_unet_run_level": [100 * (u - np.mean(D["unet_pre"]["run_dice"])) for u in D["uni"]["run_dice"]],
}

# ---------------------------------------------------------------- tumour-free and tumour patches
acc = []
for k, (name, _) in MODELS.items():
    c = D[k]["cases"]; free = c["both_empty"] + c["gt_empty_pred_not"]
    acc.append({"model": name, "runs": D[k]["n_runs"], "tumour_patches_tumour_predicted": c["both_present"],
                "tumour_patches_none_predicted": c["gt_not_pred_empty"], "tumour_free_correctly_empty": c["both_empty"],
                "tumour_free_correctly_empty_pct": 100 * c["both_empty"] / free,
                "tumour_free_false_positive": c["gt_empty_pred_not"],
                "dice_on_tumour_patches_pct": 100 * float(np.mean(list(D[k]["tumour"].values())))})

# ---------------------------------------------------------------- MobileSAM sensitivity (folds 0, 2, 4)
ref = summarise(MODELS["sam"][1], folds=(0, 2, 4))
sens = []
for fam, keys in (("decoder width", ["dec_half", "dec_double"]), ("Tversky weights", ["tv_55", "tv_64", "tv_37"])):
    rows = []
    for key in keys:
        s = summarise([SUBSET[key][1]], folds=(0, 2, 4))
        x = np.array([s["dice"][i] for i in ref["ids"]]); y = np.array([ref["dice"][i] for i in ref["ids"]])
        rows.append(dict(pair(x, y), family=fam, model=SUBSET[key][0], dice_pct=100 * x.mean(),
                         reference_pct=100 * y.mean()))
    for r, p in zip(rows, holm([r["p_wilcoxon"] for r in rows])):
        r["p_holm"] = float(p)
    sens += rows

# ---------------------------------------------------------------- detection by Gleason pattern
LABELS = {"1": "benign", "3": "pattern 3", "4": "pattern 4", "5": "pattern 5"}
grade = []
pg_core = {}
for k in ("uni", "unet_pre", "uni_lin", "uni_frz"):
    runs = D[k]["pg_runs"]
    if not runs:
        continue
    for lab, nm in LABELS.items():
        rates, ncore = [], []
        for pg in runs:
            n = sum(rec[lab][0] for rec in pg.values() if lab in rec)
            p = sum(rec[lab][1] for rec in pg.values() if lab in rec)
            rates.append(100 * p / n); ncore.append(sum(1 for rec in pg.values() if lab in rec))
        # per-core rate averaged over runs (cores with at least 10,000 pixels of the label)
        cores = {}
        for cid in runs[0]:
            v = [pg[cid][lab][1] / pg[cid][lab][0] for pg in runs if lab in pg.get(cid, {}) and pg[cid][lab][0] >= 10000]
            if len(v) == len(runs):
                cores[cid] = float(np.mean(v))
        pg_core[(k, lab)] = cores
        grade.append({"model": MODELS[k][0], "runs_with_counts": len(runs), "label": nm,
                      "pixels_called_tumour_pct": float(np.mean(rates)), "per_run_pct": rates,
                      "cores_with_label": ncore[0], "cores_10k_pixels": len(cores)})
grade_tests = []
for lab, nm in LABELS.items():
    a, b = pg_core[("uni", lab)], pg_core[("unet_pre", lab)]
    ids = sorted(set(a) & set(b))
    if len(ids) >= 6:
        grade_tests.append(dict(pair([a[i] for i in ids], [b[i] for i in ids]), label=nm,
                                model_a="FrozenSE-UNI", model_b="U-Net (ImageNet)"))


def write(name, rows):
    import csv
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(OUT, name), "w", newline="") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items()})


write("replicate_main_results.csv", main)
write("replicate_paired_tests.csv", tests)
write("replicate_per_slide_dice.csv", slides)
write("replicate_patch_accounting.csv", acc)
write("sensitivity_decoder_width_tversky.csv", sens)
write("detection_by_gleason_pattern.csv", grade)
write("detection_by_gleason_pattern_tests.csv", grade_tests)
json.dump({"main": main, "tests": tests, "extra": extra, "patch_accounting": acc, "sensitivity": sens,
           "grade": grade, "grade_tests": grade_tests, "slides": slides},
          open(os.path.join(OUT, "replicate_facts.json"), "w"), indent=1, default=float)
print("wrote", OUT)
