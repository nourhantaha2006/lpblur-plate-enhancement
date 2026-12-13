# Grayscale License Plate Image Enhancement (LPBlur)

Image Processing course project. Classical, grayscale enhancement of motion-blurred
license plate photographs from the **LPBlur** dataset, compared against the sharp
reference photographs with **PSNR, SSIM and MSE**.

The headline result is a negative one, and it is the point of the project: on 600
unseen pairs, **no classical enhancement operator improved full-reference fidelity**
over the unprocessed input. The operators that visibly restore character edges
(CLAHE, Wiener filtering) *lower* PSNR because they also amplify the noise and
ringing that the blur had smoothed away. Edge energy, which is what tracks
legibility, moves in the opposite direction to PSNR.

## Dataset

LPBlur — *A Dataset and Model for Realistic License Plate Deblurring*, Gong et al.,
IJCAI 2024 — <https://github.com/haoyGONG/LPDGAN>

The archive linked from that README (`LPBlur.zip`) contains **10,408** paired files in
`LPBlur/blur` and `LPBlur/sharp`, **350 × 150 px** JPEG.

Two notes where the release differs from the project brief: the brief quotes 10,288
pairs (the release contains 10,408) and 224 × 112 px (that is the size the paper's
network resizes to; the files themselves are 350 × 150). All processing here is done
at the native resolution.

The release carries **no condition labels** — nothing marks which pairs are low-light
or rainy — so the low-light group used in the report is defined by measurement: a
sharp-reference mean gray level below 60, which covers 26.8 % of the dataset.

## What is implemented

Everything in `src/methods.py` is written from histogram, kernel and Fourier
primitives. No `cv2.equalizeHist`, `cv2.createCLAHE` or `skimage.restoration.wiener`
is used anywhere in the pipeline.

| Method | Implementation |
|---|---|
| Histogram equalisation | 256-bin CDF mapping, global |
| CLAHE | tiled histograms, clip limit, uniform redistribution, bilinear interpolation between tile centres |
| Gamma correction | `255·(x/255)^γ` |
| Unsharp masking | `x + amount·(x − G_σ*x)` |
| Gaussian / median filtering | isotropic smoothing, square median |
| Wiener filtering | frequency-domain `conj(H)·G/(|H|²+K)` with a centred parametric motion PSF and symmetric padding; plus a per-image PSF search using Laplacian variance |
| Retinex (SSR) | `log(I) − log(G_σ*I)`, rescaled to the input's mean/std |
| Combinations | CLAHE+Unsharp, Wiener+CLAHE, Wiener+Median |

`src/metrics.py` implements MSE, PSNR, SSIM, MAE and gradient magnitude from
scratch. The SSIM implementation was validated against
`skimage.metrics.structural_similarity`: **max absolute difference 0.000000** over 20
test images (`tools/validate_against_reference.py`).

## Protocol

* **Subset**: 1,100 pairs drawn at random with seed 2026 from the 10,408, stratified
  by exposure.
* **Tuning split**: 500 pairs. **Test split**: 600 pairs. Disjoint, asserted in code.
  No parameter was selected on a test image.
* **Tuning objective** (tuning split only): restored edge energy relative to the
  sharp reference, exposure match, contrast match, and a penalty on clipped pixels.
  PSNR/SSIM are deliberately *not* the tuning criterion — tuned for SSIM, every
  operator collapses toward the identity (γ = 1, unsharp at its weakest setting,
  Gaussian σ = 2.0, i.e. the fidelity metric prefers a *blurrier* image than the
  input). `results/tuning_grid.csv` records every configuration evaluated, and
  `results/tuning_pure_ssim_optima.json` records that collapse.

## Results (600 test pairs, means)

| Method | PSNR (dB) | SSIM | MSE | ΔPSNR |
|---|---|---|---|---|
| Blurred input | 23.32 | 0.7050 | 544.2 | — |
| Median filtering | 23.33 | 0.7069 | 543.7 | +0.01 |
| Gaussian filtering | 23.33 | 0.7058 | 544.0 | +0.00 |
| Wiener + Median | 23.18 | 0.6886 | 555.0 | −0.14 |
| Wiener | 23.04 | 0.6637 | 562.7 | −0.28 |
| Wiener (adaptive PSF) | 22.96 | 0.6553 | 566.2 | −0.36 |
| Unsharp masking | 22.92 | 0.6609 | 571.3 | −0.40 |
| CLAHE | 21.46 | 0.6761 | 627.4 | −1.87 |
| CLAHE + Unsharp | 21.25 | 0.6446 | 652.4 | −2.07 |
| Wiener + CLAHE | 20.96 | 0.5960 | 670.3 | −2.36 |
| Gamma correction (γ=0.8) | 20.12 | 0.6849 | 736.8 | −3.20 |
| Retinex (SSR) | 20.05 | 0.6319 | 979.0 | −3.27 |
| Histogram equalisation | 11.11 | 0.4345 | 6368.0 | −12.21 |

Full tables including standard deviations, per-image win counts, Wilcoxon p-values
against the input and per-condition breakdown:
`results/summary.md`, `results/summary.csv`, `results/summary_by_condition.csv`.

## Repository layout

```
src/data.py         dataset access, BT.601 grayscale, index, stratified split
src/methods.py      every enhancement operator, from scratch
src/metrics.py      MSE, PSNR, SSIM, MAE, gradient magnitude, from scratch
src/tune.py         parameter search on the tuning split
src/evaluate.py     metrics on the test split -> results/*.csv
src/figures.py      all figures + the 12 visual comparisons
src/make_report.py  report HTML -> PDF
src/make_slides.py  presentation PPTX
tools/validate_against_reference.py   SSIM/CLAHE cross-check vs scikit-image
results/            metrics tables, figures, tuning grid, split, params
report/             report.pdf, report.html, presentation.pptx
```

## How to run

```bash
# 1. Get the data: download LPBlur.zip from the link in github.com/haoyGONG/LPDGAN
#    and unzip it so you have LPBlur/blur/*.jpg and LPBlur/sharp/*.jpg
export LPBLUR_ROOT=/path/to/LPBlur

pip install numpy scipy pillow matplotlib python-pptx

python3 src/data.py results/index.csv   # cache brightness stats (~20 s)
python3 src/tune.py                     # parameters, tuning split only (~6 min)
python3 src/evaluate.py                 # metrics on the test split (~2 min)
python3 src/figures.py                  # figures + 12 visual comparisons
python3 src/make_report.py              # report/report.pdf  (needs wkhtmltopdf)
python3 src/make_slides.py              # report/presentation.pptx
```

`results/split.json` and `results/params.json` are committed, so `evaluate.py`
reproduces the exact numbers in the report without re-running the search.

## Deliverables

| Brief requirement | Where |
|---|---|
| Source code (Python) | `src/` |
| 10+ visual comparisons | `results/figures/example_01..12.png`, report §6 |
| PSNR / SSIM / MSE tables | `results/summary.*`, report §5 |
| Discussion of each method | report §7 |
| Final report | `report/report.pdf` |
| Presentation | `report/presentation.pptx` |

## Not done

OCR-based readability was not measured. LPBlur ships no text annotations, so there is
no ground truth to score character recognition against, and a character-count or
confidence proxy would be a weaker claim than the restored-edge-energy measure that
is reported. Deep-learning restoration is an optional extension in the brief and was
not attempted.
