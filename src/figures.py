"""Build every figure in the report from the evaluated results.

Figures are written to results/figures/. The 12 visual-comparison examples are
chosen deterministically from the test split (four per brightness band, plus
the four worst blurred inputs) and their file names are saved to
results/example_names.json so the report is reproducible.
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import data
import metrics
import methods

FIG = "results/figures"
METHOD_ORDER = ["blur (input)", "Histogram Equalization", "CLAHE",
                "Gamma Correction", "Unsharp Masking", "Gaussian Filtering",
                "Median Filtering", "Wiener Filtering",
                "Wiener Filtering (adaptive PSF)", "Richardson-Lucy",
                "Richardson-Lucy (adaptive PSF)", "Retinex (SSR)",
                "CLAHE + Unsharp (combined)", "Wiener + CLAHE (combined)",
                "Wiener + Median (combined)"]
SHORT = {
    "blur (input)": "Blurred input",
    "Histogram Equalization": "Histogram EQ",
    "CLAHE": "CLAHE",
    "Gamma Correction": "Gamma",
    "Unsharp Masking": "Unsharp",
    "Gaussian Filtering": "Gaussian",
    "Median Filtering": "Median",
    "Wiener Filtering": "Wiener",
    "Wiener Filtering (adaptive PSF)": "Wiener (adaptive)",
    "Richardson-Lucy": "Richardson-Lucy",
    "Richardson-Lucy (adaptive PSF)": "RL (adaptive)",
    "Retinex (SSR)": "Retinex",
    "CLAHE + Unsharp (combined)": "CLAHE+Unsharp",
    "Wiener + CLAHE (combined)": "Wiener+CLAHE",
    "Wiener + Median (combined)": "Wiener+Median",
}


def load_rows(path="results/per_image_metrics.csv"):
    import csv
    rows = []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            for k in ("mse", "psnr", "ssim", "mae", "grad", "runtime_ms"):
                r[k] = float(r[k])
            rows.append(r)
    return rows


def pick_examples(rows, index, n=12):
    """Deterministic, diverse choice of example images from the test split.

    Six low-light and six normal-light pairs, sampled across the degradation
    range of each group (quantiles 0.15 to 0.90 of input PSNR) so the figures
    show typical behaviour rather than only the worst cases.
    """
    base = [r for r in rows if r["method"] == "blur (input)"]
    picks = []
    for cond in ("low-light", "normal-light"):
        grp = sorted([r for r in base if r["condition"] == cond],
                     key=lambda r: r["psnr"])
        if not grp:
            continue
        for q in (0.15, 0.30, 0.45, 0.60, 0.75, 0.90):
            picks.append(grp[min(int(q * len(grp)), len(grp) - 1)]["name"])
    seen, out = set(), []
    for p in picks:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out[:n]


def fig_example(name, registry, path, cond):
    blur, sharp = data.load_gray_pair(name)
    panels = [("Blurred input", blur), ("Sharp reference", sharp)]
    for key, (label, fn) in registry.items():
        panels.append((SHORT[label], fn(blur)))
    fig, axes = plt.subplots(4, 4, figsize=(13.5, 6.2))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (title, img) in zip(axes.ravel(), panels):
        ax.imshow(np.clip(img, 0, 255), cmap="gray", vmin=0, vmax=255)
        ps = metrics.psnr(img, sharp)
        ss = metrics.ssim(img, sharp)
        if title.startswith("Blurred"):
            subtitle = "PSNR %.2f  SSIM %.3f" % (ps, ss)
        elif title.startswith("Sharp"):
            subtitle = "reference"
        else:
            subtitle = "PSNR %.2f  SSIM %.3f" % (ps, ss)
        ax.set_title("%s\n%s" % (title, subtitle), fontsize=8.5)
    fig.suptitle("%s  (%s)" % (name, cond), fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    rows = load_rows()
    index = {r["name"]: r for r in data.load_index("results/index.csv")}
    with open("results/params.json") as fh:
        params = json.load(fh)
    registry = methods.build_methods(params)

    # ---- figure 1: degradation analysis --------------------------------
    tuning, test, meta = data.load_split("results/split.json")
    sample = test[:120]
    hb, hs, means, mses = [], [], [], []
    for name in sample:
        b, s = data.load_gray_pair(name)
        hb.append(np.histogram(b, bins=64, range=(0, 256))[0] / b.size)
        hs.append(np.histogram(s, bins=64, range=(0, 256))[0] / s.size)
        means.append(s.mean())
        mses.append(metrics.mse(b, s))
    hb = np.mean(hb, axis=0)
    hs = np.mean(hs, axis=0)
    centers = np.linspace(0, 256, 65)[:-1] + 2

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.6))
    axes[0].plot(centers, hs, label="sharp reference", lw=2)
    axes[0].plot(centers, hb, label="blurred input", lw=2)
    axes[0].set_xlabel("gray level")
    axes[0].set_ylabel("fraction of pixels")
    axes[0].set_title("Mean intensity distribution")
    axes[0].legend(fontsize=8)
    axes[1].scatter(means, mses, s=12, alpha=0.7)
    axes[1].axvline(data.LOWLIGHT_MEAN, color="crimson", ls="--", lw=1)
    axes[1].text(data.LOWLIGHT_MEAN + 3, max(mses) * 0.92,
                 "low-light threshold", color="crimson", fontsize=8)
    axes[1].set_xlabel("sharp-reference mean gray level")
    axes[1].set_ylabel("MSE (blur vs sharp)")
    axes[1].set_title("Degradation severity vs exposure")
    base = {r["name"]: r for r in rows if r["method"] == "blur (input)"}
    ps = [base[n]["psnr"] for n in sample]
    axes[2].scatter(means, ps, s=12, alpha=0.7, color="darkorange")
    axes[2].set_xlabel("sharp-reference mean gray level")
    axes[2].set_ylabel("PSNR of input (dB)")
    axes[2].set_title("Input fidelity vs exposure")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_degradation.png"), dpi=140)
    plt.close(fig)

    # ---- figure 2: metric bars -----------------------------------------
    with open("results/summary.csv") as fh:
        import csv
        summ = list(csv.DictReader(fh))
    names = [r["method"] for r in summ]
    short = [SHORT.get(n, n) for n in names]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, key, title in zip(axes, ("psnr_mean", "ssim_mean", "mse_mean"),
                              ("PSNR (dB) - higher is better",
                               "SSIM - higher is better",
                               "MSE - lower is better")):
        vals = [float(r[key]) for r in summ]
        colors = ["#444444" if n == "blur (input)" else "#4C78A8" for n in names]
        y = np.arange(len(names))
        ax.barh(y, vals, color=colors)
        ax.set_yticks(y)
        ax.set_yticklabels(short, fontsize=7.5)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=9)
        for yi, v in zip(y, vals):
            ax.text(v, yi, " %.2f" % v if key != "ssim_mean" else " %.3f" % v,
                    va="center", fontsize=7)
        if key == "ssim_mean":
            ax.set_xlim(min(vals) - 0.02, max(vals) + 0.03)
        else:
            ax.set_xlim(0, max(vals) * 1.15)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_metrics.png"), dpi=140)
    plt.close(fig)

    # ---- figure 3: condition breakdown ---------------------------------
    import csv
    cond_rows = list(csv.DictReader(open("results/summary_by_condition.csv")))
    methods_order = [m for m in METHOD_ORDER if any(r["method"] == m for r in cond_rows)]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
    width = 0.38
    x = np.arange(len(methods_order))
    for ax, key, title in zip(axes, ("psnr_mean", "ssim_mean"),
                              ("PSNR (dB)", "SSIM")):
        for j, cond in enumerate(("normal-light", "low-light")):
            vals = [float([r for r in cond_rows if r["method"] == m
                           and r["condition"] == cond][0][key]) for m in methods_order]
            ax.bar(x + (j - 0.5) * width, vals, width, label=cond)
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT.get(m, m) for m in methods_order],
                           rotation=45, ha="right", fontsize=7.5)
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_conditions.png"), dpi=140)
    plt.close(fig)

    # ---- figure 4: edge energy ratio -----------------------------------
    base = {r["name"]: r for r in rows if r["method"] == "blur (input)"}
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ratios, labels = [], []
    sharp_grad = {}
    for name in sorted(set(r["name"] for r in rows))[:150]:
        _, s = data.load_gray_pair(name)
        sharp_grad[name] = metrics.gradient_magnitude(s)
    for m in METHOD_ORDER:
        rs = [r for r in rows if r["method"] == m and r["name"] in sharp_grad]
        if not rs:
            continue
        labels.append(SHORT.get(m, m))
        ratios.append(float(np.mean([r["grad"] / sharp_grad[r["name"]] for r in rs])))
    ax.barh(np.arange(len(labels)), ratios, color="#4C78A8")
    ax.axvline(1.0, color="crimson", ls="--", lw=1)
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("edge energy relative to the sharp reference (1.0 = restored)")
    ax.set_title("Restored edge energy, averaged over 150 test images", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_edge_energy.png"), dpi=140)
    plt.close(fig)

    # ---- figures 5..16: visual comparisons ------------------------------
    picks = pick_examples(rows, index, 12)
    with open("results/example_names.json", "w") as fh:
        json.dump(picks, fh, indent=1)
    for i, name in enumerate(picks, start=1):
        cond = data.condition_of(index[name]["sharp_mean"])
        fig_example(name, registry, os.path.join(FIG, "example_%02d.png" % i), cond)
        print("example %02d %s (%s)" % (i, name, cond), flush=True)

    print("figures written to", FIG)


if __name__ == "__main__":
    main()
