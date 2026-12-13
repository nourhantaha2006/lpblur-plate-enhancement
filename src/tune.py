"""Parameter selection on the tuning split only.

The test split is never touched here. For every candidate configuration the
script records, on the tuning images:

    ssim, psnr, |mean difference|, |std difference|, edge-energy ratio R and
    the clipped-pixel fraction, all against the sharp reference.

Configurations are ranked with a legibility-oriented score

    J = 0.40 * (1 - |log R|)              edge energy restored to reference level
      + 0.20 * (1 - |dMean| / 255)        exposure matches the reference
      + 0.20 * (1 - |dStd| / 255)         global contrast matches the reference
      + 0.20 * (1 - clip_fraction)        no saturation blow-out

where R = mean gradient magnitude of the enhanced image divided by that of the
sharp reference. The reported evaluation metrics (PSNR, SSIM, MSE) are
deliberately NOT the tuning criterion: optimising the score you are about to
report is circular, and on this dataset it collapses every operator toward the
identity (gamma = 1, unsharp amount ~ 0) because the blurred input is already
the closest thing to the reference in the low frequencies. Tuning for restored
edge energy instead matches the stated goal of the project, and the
pure-SSIM optimum of each grid is still stored so the report can quantify that
collapse.

Outputs (under results/):
    tuning_grid.csv    every configuration evaluated
    params.json        the selected parameters used by evaluate.py
"""

import argparse
import itertools
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import data
import metrics
import methods


def composite(ssim, dmean, dstd, edge_ratio, clip_frac):
    edge_term = 1.0 - abs(np.log(max(edge_ratio, 1e-3)))
    return (0.40 * edge_term
            + 0.20 * (1 - dmean / 255.0)
            + 0.20 * (1 - dstd / 255.0)
            + 0.20 * (1 - clip_frac))


def evaluate_config(fn, names, cache):
    ss, ps, dm, ds, er, cf, t = [], [], [], [], [], [], []
    for name in names:
        blur, sharp = cache[name]
        t0 = time.perf_counter()
        out = fn(blur)
        t.append(time.perf_counter() - t0)
        ss.append(metrics.ssim(out, sharp))
        ps.append(metrics.psnr(out, sharp))
        dm.append(abs(out.mean() - sharp.mean()))
        ds.append(abs(out.std() - sharp.std()))
        g_sharp = metrics.gradient_magnitude(sharp)
        er.append(metrics.gradient_magnitude(out) / max(g_sharp, 1e-6))
        cf.append(float(np.mean((out <= 0.5) | (out >= 254.5))))
    return {
        "ssim": float(np.mean(ss)),
        "psnr": float(np.mean(ps)),
        "dmean": float(np.mean(dm)),
        "dstd": float(np.mean(ds)),
        "edge_ratio": float(np.mean(er)),
        "clip": float(np.mean(cf)),
        "ms_per_image": float(1000 * np.mean(t)),
    }


def grid_for(method, base):
    """Candidate parameter dictionaries for one method."""
    if method == "hist_eq":
        return [{}]
    if method == "clahe":
        return [{"clip_limit": c, "grid": list(g)}
                for c, g in itertools.product([1.0, 2.0, 3.0, 4.0],
                                              [(4, 4), (8, 8), (12, 12)])]
    if method == "gamma":
        return [{"gamma": g} for g in [0.4, 0.6, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0]]
    if method == "unsharp":
        return [{"sigma": s, "amount": a}
                for s, a in itertools.product([0.5, 0.8, 1.2, 1.6, 2.0],
                                              [0.5, 1.0, 1.5, 2.0])]
    if method == "gaussian":
        return [{"sigma": s} for s in [0.4, 0.6, 0.8, 1.0, 1.5, 2.0]]
    if method == "median":
        return [{"size": s} for s in [3, 5]]
    if method == "wiener":
        return [{"length": L, "angle": 0.0, "K": K}
                for L, K in itertools.product([3, 5, 7, 9, 11, 13],
                                              [0.002, 0.01, 0.05])]
    if method == "wiener_adaptive":
        return [{"lengths": [3, 5, 7, 9, 11, 13], "angle": 0.0, "K": K}
                for K in [0.002, 0.01, 0.05]]
    if method == "retinex":
        return [{"sigma": s} for s in [15, 30, 60, 120]]
    if method == "richardson_lucy":
        return [{"length": L, "angle": 0.0, "iterations": it}
                for L, it in itertools.product([5, 7, 9, 11], [10, 20, 30])]
    if method == "richardson_lucy_adaptive":
        return [{"lengths": [3, 5, 7, 9, 11, 13], "angle": 0.0,
                 "iterations": it} for it in [10, 20]]
    if method == "combo_clahe_unsharp":
        c = base["clahe"]
        return [{"clip_limit": c["clip_limit"], "grid": list(c["grid"]),
                 "sigma": s, "amount": a}
                for s, a in itertools.product([0.8, 1.2], [0.8, 1.2, 1.6])]
    if method == "combo_wiener_median":
        w = base["wiener"]
        return [{"length": w["length"], "angle": w["angle"], "K": w["K"],
                 "size": s} for s in [3, 5]]
    if method == "combo_wiener_clahe":
        w, c = base["wiener"], base["clahe"]
        return [{"length": w["length"], "angle": w["angle"], "K": w["K"],
                 "clip_limit": c["clip_limit"], "grid": list(c["grid"])}]
    raise ValueError(method)


def make_fn(method, p):
    if method == "hist_eq":
        return methods.hist_eq
    if method == "clahe":
        return lambda x: methods.clahe(x, p["clip_limit"], tuple(p["grid"]))
    if method == "gamma":
        return lambda x: methods.gamma_correct(x, p["gamma"])
    if method == "unsharp":
        return lambda x: methods.unsharp_mask(x, p["sigma"], p["amount"])
    if method == "gaussian":
        return lambda x: methods.gaussian_smooth(x, p["sigma"])
    if method == "median":
        return lambda x: methods.median_smooth(x, p["size"])
    if method == "wiener":
        psf = methods.motion_psf(p["length"], p["angle"])
        return lambda x: methods.wiener_deconv(x, psf, p["K"])
    if method == "wiener_adaptive":
        return lambda x: methods.wiener_adaptive(
            x, tuple(p["lengths"]), p["angle"], p["K"])
    if method == "retinex":
        return lambda x: methods.retinex_ssr(x, p["sigma"])
    if method == "richardson_lucy":
        psf = methods.motion_psf(p["length"], p["angle"])
        return lambda x: methods.richardson_lucy(x, psf, p["iterations"])
    if method == "richardson_lucy_adaptive":
        return lambda x: methods.richardson_lucy_adaptive(
            x, tuple(p["lengths"]), p["angle"], p["iterations"])
    if method == "combo_clahe_unsharp":
        return lambda x: methods.unsharp_mask(
            methods.clahe(x, p["clip_limit"], tuple(p["grid"])),
            p["sigma"], p["amount"])
    if method == "combo_wiener_median":
        psf = methods.motion_psf(p["length"], p["angle"])
        return lambda x: methods.median_smooth(
            methods.wiener_deconv(x, psf, p["K"]), p["size"])
    if method == "combo_wiener_clahe":
        psf = methods.motion_psf(p["length"], p["angle"])
        return lambda x: methods.clahe(
            methods.wiener_deconv(x, psf, p["K"]), p["clip_limit"],
            tuple(p["grid"]))
    raise ValueError(method)


ORDER = ["hist_eq", "clahe", "gamma", "unsharp", "gaussian", "median",
         "wiener", "wiener_adaptive", "richardson_lucy",
         "richardson_lucy_adaptive", "retinex",
         "combo_clahe_unsharp", "combo_wiener_clahe", "combo_wiener_median"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="results/split.json")
    ap.add_argument("--out-params", default="results/params.json")
    ap.add_argument("--out-grid", default="results/tuning_grid.csv")
    ap.add_argument("--max-images", type=int, default=300)
    ap.add_argument("--methods", default="", help="comma separated subset")
    ap.add_argument("--append", action="store_true",
                    help="append to the grid CSV instead of overwriting")
    args = ap.parse_args()

    tuning, test, meta = data.load_split(args.split)
    names = tuning[:args.max_images]
    print("tuning on %d images (tuning split has %d, test split %d)"
          % (len(names), len(tuning), len(test)))

    cache = {n: data.load_gray_pair(n) for n in names}

    base_blur = [cache[n][0] for n in names]
    base_sharp = [cache[n][1] for n in names]
    bm = {
        "ssim": float(np.mean([metrics.ssim(b, s) for b, s in zip(base_blur, base_sharp)])),
        "psnr": float(np.mean([metrics.psnr(b, s) for b, s in zip(base_blur, base_sharp)])),
    }
    print("baseline (blurred input): PSNR %.2f  SSIM %.4f" % (bm["psnr"], bm["ssim"]))

    rows = []
    chosen, alt_ssim = {}, {}
    if args.append and os.path.exists(args.out_params):
        with open(args.out_params) as fh:
            chosen = json.load(fh)
    todo = [m.strip() for m in args.methods.split(",") if m.strip()] or ORDER
    for method in todo:
        grid = grid_for(method, chosen)
        best, best_j, best_ssim_at_best = None, -1e9, -1.0
        best_s, best_ssim = None, -1e9
        for p in grid:
            fn = make_fn(method, p)
            r = evaluate_config(fn, names, cache)
            j = composite(r["ssim"], r["dmean"], r["dstd"], r["edge_ratio"],
                          r["clip"])
            rows.append({"method": method, "params": json.dumps(p), "score": j, **r})
            if j > best_j:
                best_j, best, best_ssim_at_best = j, p, r["ssim"]
            if r["ssim"] > best_ssim:
                best_ssim, best_s = r["ssim"], p
        chosen[method] = best
        alt_ssim[method] = {"params": best_s, "ssim": best_ssim}
        print("%-22s chosen %-56s J=%.4f SSIM=%.4f | pure-SSIM optimum: %s (%.4f)"
              % (method, json.dumps(best), best_j, best_ssim_at_best,
                 json.dumps(best_s), best_ssim), flush=True)

    os.makedirs(os.path.dirname(args.out_params), exist_ok=True)
    if args.append and os.path.exists(args.out_params):
        with open(args.out_params) as fh:
            chosen = {**json.load(fh), **chosen}
    with open(args.out_params, "w") as fh:
        json.dump(chosen, fh, indent=1)
    with open(args.out_grid, "a" if args.append else "w") as fh:
        if not args.append:
            fh.write("method,params,score,ssim,psnr,dmean,dstd,edge_ratio,clip,ms_per_image\n")
        for r in rows:
            fh.write("%s,\"%s\",%.5f,%.5f,%.4f,%.4f,%.4f,%.4f,%.5f,%.3f\n"
                     % (r["method"], r["params"].replace('"', "'"),
                        r["score"], r["ssim"], r["psnr"], r["dmean"],
                        r["dstd"], r["edge_ratio"], r["clip"],
                        r["ms_per_image"]))
    pure_path = "results/tuning_pure_ssim_optima.json"
    if args.append and os.path.exists(pure_path):
        with open(pure_path) as fh:
            alt_ssim = {**json.load(fh), **alt_ssim}
    with open(pure_path, "w") as fh:
        json.dump(alt_ssim, fh, indent=1)
    print("wrote %s (%d configurations) and %s"
          % (args.out_grid, len(rows), args.out_params))


if __name__ == "__main__":
    main()
