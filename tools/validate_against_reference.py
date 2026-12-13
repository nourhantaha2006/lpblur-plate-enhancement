"""Validation of the from-scratch implementations against reference libraries.

This script is NOT part of the delivered pipeline and the project does not
import scikit-image. It exists so the report can state, with numbers, that the
hand-written SSIM and CLAHE agree with an independent reference
implementation (``skimage.metrics.structural_similarity`` and
``skimage.exposure.equalize_adapthist``).

Run:  python3 tools/validate_against_reference.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import metrics  # noqa: E402
import methods  # noqa: E402
import data  # noqa: E402


def main(n_images=20):
    try:
        from skimage.metrics import structural_similarity as sk_ssim
        from skimage.exposure import equalize_adapthist
    except ImportError:
        print("scikit-image not installed; skipping reference validation")
        return

    names = data.list_pairs()[:n_images]
    ssim_diffs = []
    clahe_diffs = []
    for name in names:
        b, s = data.load_gray_pair(name)

        # --- SSIM -------------------------------------------------------
        ours = metrics.ssim(b, s)
        # skimage expects the data range and a matching window size.
        ref = sk_ssim(b, s, data_range=255.0, gaussian_weights=True,
                      sigma=1.5, use_sample_covariance=False)
        ssim_diffs.append(abs(ours - ref))

        # --- CLAHE ------------------------------------------------------
        ours_c = methods.clahe(b, clip_limit=2.0, grid=(8, 8))
        # equalize_adapthist works on [0, 1] with kernel_size = tile size.
        ref_c = equalize_adapthist(np.clip(b, 0, 255) / 255.0,
                                   kernel_size=(b.shape[0] // 8, b.shape[1] // 8),
                                   clip_limit=0.01) * 255.0
        clahe_diffs.append(float(np.mean(np.abs(ours_c - ref_c))))

    print("images checked: %d" % len(names))
    print("SSIM  max |ours - skimage| = %.6f  (mean %.6f)"
          % (max(ssim_diffs), float(np.mean(ssim_diffs))))
    print("CLAHE mean |ours - skimage| = %.2f gray levels (mean over images)"
          % float(np.mean(clahe_diffs)))
    print("note: skimage's clip_limit is expressed as a fraction of the tile "
          "area, so the CLAHE comparison is a sanity check on structure, not "
          "an exact parameter match.")


if __name__ == "__main__":
    main()
