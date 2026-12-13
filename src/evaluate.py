"""Run every enhancement method over the test split and score it.

The test split is disjoint from the tuning split (asserted in data.make_split),
so no parameter was ever selected on these images.

Outputs:
    results/per_image_metrics.csv   one row per (image, method)
    results/summary.csv             mean / std per method + paired test vs input
    results/summary.md              the same table as markdown
"""

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import data
import metrics
import methods

METHOD_ORDER = ["blur (input)", "Histogram Equalization", "CLAHE",
                "Gamma Correction", "Unsharp Masking", "Gaussian Filtering",
                "Median Filtering", "Wiener Filtering",
                "Wiener Filtering (adaptive PSF)", "Richardson-Lucy",
                "Richardson-Lucy (adaptive PSF)", "Retinex (SSR)",
                "CLAHE + Unsharp (combined)", "Wiener + CLAHE (combined)",
                "Wiener + Median (combined)"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="results/split.json")
    ap.add_argument("--params", default="results/params.json")
    ap.add_argument("--index", default="results/index.csv")
    ap.add_argument("--out", default="results/per_image_metrics.csv")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="", help="comma separated registry keys")
    ap.add_argument("--merge", action="store_true",
                    help="merge into an existing per_image_metrics.csv")
    args = ap.parse_args()

    tuning, test, meta = data.load_split(args.split)
    assert not set(tuning) & set(test)
    with open(args.params) as fh:
        params = json.load(fh)
    registry = methods.build_methods(params)
    if args.only:
        keep = [k.strip() for k in args.only.split(",") if k.strip()]
        registry = {k: v for k, v in registry.items() if k in keep}
    index = {r["name"]: r for r in data.load_index(args.index)}

    names = test[:args.limit] if args.limit else test
    print("evaluating %d test images x %d methods" % (len(names), len(registry) + 1))

    rows = []
    t_start = time.time()
    for i, name in enumerate(names):
        blur, sharp = data.load_gray_pair(name)
        cond = data.condition_of(index[name]["sharp_mean"])
        base = metrics.all_metrics(blur, sharp)
        rows.append({"name": name, "condition": cond, "method": "blur (input)",
                     "runtime_ms": 0.0, **base})
        for key, (label, fn) in registry.items():
            t0 = time.perf_counter()
            out = fn(blur)
            dt = (time.perf_counter() - t0) * 1000.0
            m = metrics.all_metrics(out, sharp)
            rows.append({"name": name, "condition": cond, "method": label,
                         "runtime_ms": dt, **m})
        if (i + 1) % 100 == 0:
            print("  %d/%d  (%.0fs)" % (i + 1, len(names), time.time() - t_start),
                  flush=True)

    new_labels = set([label for label, _ in registry.values()])
    if args.merge and os.path.exists(args.out):
        old = []
        with open(args.out) as fh:
            for r in csv.DictReader(fh):
                if r["method"] in new_labels:
                    continue
                for k in ("mse", "psnr", "ssim", "mae", "grad", "runtime_ms"):
                    r[k] = float(r[k])
                old.append(r)
        rows = old + rows
        print("merged: %d existing rows kept, %d new rows added"
              % (len(old), len(rows) - len(old)))

    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "condition", "method", "mse", "psnr", "ssim",
                    "mae", "grad", "runtime_ms"])
        for r in rows:
            w.writerow([r["name"], r["condition"], r["method"],
                        "%.4f" % r["mse"], "%.4f" % r["psnr"],
                        "%.6f" % r["ssim"], "%.4f" % r["mae"],
                        "%.4f" % r["grad"], "%.3f" % r["runtime_ms"]])

    summarise(rows, args.out, names)
    print("done in %.0fs -> %s" % (time.time() - t_start, args.out))


def summarise(rows, per_image_csv, names):
    from scipy.stats import wilcoxon

    by_method = {}
    for r in rows:
        by_method.setdefault(r["method"], []).append(r)
    base = {r["name"]: r for r in by_method["blur (input)"]}

    out_rows = []
    for method in METHOD_ORDER:
        if method not in by_method:
            continue
        rs = by_method[method]
        psnr = np.array([r["psnr"] for r in rs])
        ssim = np.array([r["ssim"] for r in rs])
        mse = np.array([r["mse"] for r in rs])
        mae = np.array([r["mae"] for r in rs])
        grad = np.array([r["grad"] for r in rs])
        rt = np.array([r["runtime_ms"] for r in rs])
        d_psnr = psnr - np.array([base[r["name"]]["psnr"] for r in rs])
        d_ssim = ssim - np.array([base[r["name"]]["ssim"] for r in rs])
        if method == "blur (input)":
            p_val = 1.0
        else:
            try:
                p_val = float(wilcoxon(psnr, np.array(
                    [base[r["name"]]["psnr"] for r in rs])).pvalue)
            except ValueError:
                p_val = 1.0
        out_rows.append({
            "method": method,
            "n": len(rs),
            "psnr_mean": psnr.mean(), "psnr_std": psnr.std(),
            "ssim_mean": ssim.mean(), "ssim_std": ssim.std(),
            "mse_mean": mse.mean(), "mse_std": mse.std(),
            "mae_mean": mae.mean(),
            "grad_mean": grad.mean(),
            "psnr_delta": d_psnr.mean(), "ssim_delta": d_ssim.mean(),
            "wins_psnr": int((d_psnr > 0).sum()),
            "wilcoxon_p_vs_input": p_val,
            "runtime_ms": rt.mean(),
        })

    path = "results/summary.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        for r in out_rows:
            w.writerow({k: ("%.6g" % v if isinstance(v, float) else v)
                        for k, v in r.items()})

    with open("results/summary.md", "w") as fh:
        fh.write("| Method | PSNR (dB) | SSIM | MSE | MAE | Grad | "
                 "dPSNR vs input | dSSIM vs input | PSNR wins | p (Wilcoxon) | ms/img |\n")
        fh.write("|---|---|---|---|---|---|---|---|---|---|---|\n")
        for r in out_rows:
            fh.write("| %s | %.2f +/- %.2f | %.4f +/- %.4f | %.1f | %.2f | %.2f | "
                     "%+.2f | %+.4f | %d/%d | %.1e | %.1f |\n"
                     % (r["method"], r["psnr_mean"], r["psnr_std"],
                        r["ssim_mean"], r["ssim_std"], r["mse_mean"],
                        r["mae_mean"], r["grad_mean"], r["psnr_delta"],
                        r["ssim_delta"], r["wins_psnr"], r["n"],
                        r["wilcoxon_p_vs_input"], r["runtime_ms"]))

    # per-condition breakdown
    with open("results/summary_by_condition.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["condition", "method", "n", "psnr_mean", "ssim_mean",
                    "mse_mean", "grad_mean", "psnr_delta", "ssim_delta"])
        for cond in ("normal-light", "low-light"):
            for method in METHOD_ORDER:
                rs = [r for r in by_method.get(method, []) if r["condition"] == cond]
                if not rs:
                    continue
                ps = np.mean([r["psnr"] for r in rs])
                ss = np.mean([r["ssim"] for r in rs])
                bps = np.mean([base[r["name"]]["psnr"] for r in rs])
                bss = np.mean([base[r["name"]]["ssim"] for r in rs])
                w.writerow([cond, method, len(rs), "%.3f" % ps, "%.5f" % ss,
                            "%.1f" % np.mean([r["mse"] for r in rs]),
                            "%.2f" % np.mean([r["grad"] for r in rs]),
                            "%+.3f" % (ps - bps), "%+.5f" % (ss - bss)])
    print("wrote results/summary.csv, results/summary.md, "
          "results/summary_by_condition.csv")


if __name__ == "__main__":
    main()
