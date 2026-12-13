"""Dataset access, grayscale conversion and the tuning/test split.

Dataset: LPBlur (Gong et al., IJCAI 2024), https://github.com/haoyGONG/LPDGAN
Release used: LPBlur.zip (Google Drive, link in the repository README),
10408 paired files in LPBlur/blur and LPBlur/sharp, 350x150 JPEG.

Grayscale conversion is one fixed luminance transform applied identically to
the blurred image and its sharp reference (BT.601):
    Y = 0.299 R + 0.587 G + 0.114 B
"""

import json
import os

import numpy as np
from PIL import Image

ROOT = os.environ.get("LPBLUR_ROOT", "/tmp/lpblur/LPBlur")
BLUR_DIR = os.path.join(ROOT, "blur")
SHARP_DIR = os.path.join(ROOT, "sharp")

BT601 = np.array([0.299, 0.587, 0.114], dtype=np.float64)


def list_pairs(root=ROOT):
    """All file names that exist in both blur/ and sharp/, sorted."""
    blur_dir = os.path.join(root, "blur")
    sharp_dir = os.path.join(root, "sharp")
    names = sorted(f for f in os.listdir(blur_dir) if f.lower().endswith(".jpg"))
    return [f for f in names if os.path.exists(os.path.join(sharp_dir, f))]


def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)


def to_gray(rgb):
    """BT.601 luminance, identical for blurred and sharp images."""
    return rgb[..., 0] * BT601[0] + rgb[..., 1] * BT601[1] + rgb[..., 2] * BT601[2]


def load_gray_pair(name, root=ROOT):
    """Return (blurred_gray, sharp_gray) as float64 arrays in [0, 255]."""
    b = to_gray(load_rgb(os.path.join(root, "blur", name)))
    s = to_gray(load_rgb(os.path.join(root, "sharp", name)))
    return b, s


def load_rgb_pair(name, root=ROOT):
    b = load_rgb(os.path.join(root, "blur", name))
    s = load_rgb(os.path.join(root, "sharp", name))
    return b, s


# ----------------------------------------------------------------------------
# index + split
# ----------------------------------------------------------------------------
def build_index(out_csv, root=ROOT):
    """Cache per-image brightness statistics used for stratification."""
    names = list_pairs(root)
    rows = []
    for i, name in enumerate(names):
        b, s = load_gray_pair(name, root)
        rows.append((name, s.mean(), s.std(), b.mean(), b.std(),
                     float(np.mean((b - s) ** 2))))
        if (i + 1) % 2000 == 0:
            print("indexed %d/%d" % (i + 1, len(names)), flush=True)
    with open(out_csv, "w") as fh:
        fh.write("name,sharp_mean,sharp_std,blur_mean,blur_std,blur_mse\n")
        for r in rows:
            fh.write("%s,%.4f,%.4f,%.4f,%.4f,%.4f\n" % r)
    return rows


def load_index(csv_path):
    with open(csv_path) as fh:
        next(fh)
        rows = []
        for line in fh:
            p = line.strip().split(",")
            rows.append({"name": p[0], "sharp_mean": float(p[1]),
                         "sharp_std": float(p[2]), "blur_mean": float(p[3]),
                         "blur_std": float(p[4]), "blur_mse": float(p[5])})
    return rows


LOWLIGHT_MEAN = 60.0  # sharp-reference mean gray below this = low-light


def condition_of(sharp_mean, threshold=LOWLIGHT_MEAN):
    return "low-light" if sharp_mean < threshold else "normal-light"


def make_split(index, n_tuning=500, n_test=1000, seed=2026,
               threshold=LOWLIGHT_MEAN):
    """Stratified split of the subset into a tuning set and a test set.

    The subset is drawn at random (fixed seed) from all 10408 pairs and
    stratified by brightness condition, so both splits carry the same mix of
    low-light and normal-light plates. The test split is never used for
    parameter selection.
    """
    rng = np.random.default_rng(seed)
    by_cond = {"low-light": [], "normal-light": []}
    for r in index:
        by_cond[condition_of(r["sharp_mean"], threshold)].append(r["name"])
    tuning, test = [], []
    for cond, names in by_cond.items():
        names = list(names)
        rng.shuffle(names)
        share = len(names) / len(index)
        nt = int(round(n_tuning * share))
        ne = int(round(n_test * share))
        tuning += names[:nt]
        test += names[nt:nt + ne]
    tuning.sort()
    test.sort()
    assert not set(tuning) & set(test), "tuning and test splits overlap"
    return tuning, test


def save_split(path, tuning, test, threshold=LOWLIGHT_MEAN):
    with open(path, "w") as fh:
        json.dump({"seed": 2026, "n_tuning": len(tuning), "n_test": len(test),
                   "lowlight_threshold": threshold,
                   "tuning": tuning, "test": test}, fh, indent=1)


def load_split(path):
    with open(path) as fh:
        d = json.load(fh)
    return d["tuning"], d["test"], d


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "results/index.csv"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    rows = build_index(out)
    means = np.array([r[1] for r in rows])
    print("pairs: %d" % len(rows))
    print("sharp mean: min %.1f  p10 %.1f  median %.1f  p90 %.1f  max %.1f"
          % (means.min(), np.percentile(means, 10), np.median(means),
             np.percentile(means, 90), means.max()))
    print("low-light (<%d): %d (%.1f%%)" % (
        LOWLIGHT_MEAN, (means < LOWLIGHT_MEAN).sum(),
        100.0 * (means < LOWLIGHT_MEAN).mean()))
