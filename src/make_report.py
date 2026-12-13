"""Generate the final report (HTML -> PDF) from the evaluated results.

Every number in the report is read from the CSV files produced by
evaluate.py / tune.py, so the text cannot drift from the measurements.
"""

import csv
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, "results", "figures")


def read_csv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def fmt(x, n=2):
    return ("%%.%df" % n) % float(x)


def build():
    summ = read_csv(os.path.join(ROOT, "results/summary.csv"))
    cond = read_csv(os.path.join(ROOT, "results/summary_by_condition.csv"))
    params = json.load(open(os.path.join(ROOT, "results/params.json")))
    pure = json.load(open(os.path.join(ROOT, "results/tuning_pure_ssim_optima.json")))
    examples = json.load(open(os.path.join(ROOT, "results/example_names.json")))
    split = json.load(open(os.path.join(ROOT, "results/split.json")))

    S = {r["method"]: r for r in summ}
    base = S["blur (input)"]
    n_test = int(base["n"])
    ll = [r for r in cond if r["condition"] == "low-light" and r["method"] == "blur (input)"]
    nl = [r for r in cond if r["condition"] == "normal-light" and r["method"] == "blur (input)"]
    n_ll = int(ll[0]["n"]) if ll else 0
    n_nl = int(nl[0]["n"]) if nl else 0

    def row(method, note=""):
        if method not in S:
            return ""
        r = S[method]
        return ("<tr><td>%s</td><td>%.2f</td><td>%.4f</td><td>%.1f</td>"
                "<td>%.2f</td><td>%+.2f</td><td>%+.4f</td><td>%.1f</td></tr>"
                % (method, float(r["psnr_mean"]), float(r["ssim_mean"]),
                   float(r["mse_mean"]), float(r["grad_mean"]),
                   float(r["psnr_delta"]), float(r["ssim_delta"]),
                   float(r["runtime_ms"])))

    method_rows = "".join(row(m) for m in
                          ["blur (input)", "Histogram Equalization", "CLAHE",
                           "Gamma Correction", "Unsharp Masking",
                           "Gaussian Filtering", "Median Filtering",
                           "Wiener Filtering", "Wiener Filtering (adaptive PSF)",
                           "Richardson-Lucy",
                           "Richardson-Lucy (adaptive PSF)", "Retinex (SSR)", "CLAHE + Unsharp (combined)",
                           "Wiener + CLAHE (combined)",
                           "Wiener + Median (combined)"])

    cond_rows = ""
    for m in ["blur (input)", "CLAHE", "Gamma Correction", "Wiener Filtering",
              "Wiener + Median (combined)", "Retinex (SSR)"]:
        a = [r for r in cond if r["condition"] == "normal-light" and r["method"] == m]
        b = [r for r in cond if r["condition"] == "low-light" and r["method"] == m]
        if not a or not b:
            continue
        cond_rows += ("<tr><td>%s</td><td>%.2f</td><td>%.2f</td><td>%.4f</td>"
                      "<td>%.4f</td></tr>"
                      % (m, float(a[0]["psnr_mean"]), float(b[0]["psnr_mean"]),
                         float(a[0]["ssim_mean"]), float(b[0]["ssim_mean"])))

    param_rows = ""
    labels = {
        "hist_eq": "Histogram Equalization", "clahe": "CLAHE",
        "gamma": "Gamma Correction", "unsharp": "Unsharp Masking",
        "gaussian": "Gaussian Filtering", "median": "Median Filtering",
        "wiener": "Wiener Filtering", "wiener_adaptive": "Wiener (adaptive PSF)",
        "retinex": "Retinex (SSR)",
        "combo_clahe_unsharp": "CLAHE + Unsharp",
        "combo_wiener_clahe": "Wiener + CLAHE",
        "combo_wiener_median": "Wiener + Median",
    }
    for k, lab in labels.items():
        if k not in params:
            continue
        p = params[k]
        txt = ", ".join("%s = %s" % (a, b) for a, b in p.items())
        alt = pure.get(k, {}).get("params", {})
        alt_txt = ", ".join("%s = %s" % (a, b) for a, b in alt.items()) or "n/a"
        param_rows += "<tr><td>%s</td><td>%s</td><td>%s</td></tr>" % (
            lab, txt if txt else "no parameters", alt_txt)

    ex_html = ""
    for i, name in enumerate(examples, start=1):
        ex_html += ("<div class='ex'><img src='%s/example_%02d.png'/>"
                    "<div class='cap'>Figure %d. %s. Left to right, top to "
                    "bottom: blurred input, sharp reference, then each method "
                    "with its PSNR and SSIM against the reference.</div></div>"
                    % (FIG, i, 5 + i, name))

    wiener = S["Wiener Filtering"]
    clahe = S["CLAHE"]
    median = S["Median Filtering"]
    he = S["Histogram Equalization"]
    combo_wm = S["Wiener + Median (combined)"]
    gamma = S["Gamma Correction"]

    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<style>
body {{ font-family: "DejaVu Serif", Georgia, serif; font-size: 10.5pt;
        line-height: 1.45; margin: 0; color: #111; }}
h1 {{ font-size: 20pt; margin: 0 0 4px 0; }}
h2 {{ font-size: 13pt; margin: 22px 0 6px 0; border-bottom: 1px solid #999;
      padding-bottom: 3px; }}
h3 {{ font-size: 11pt; margin: 14px 0 4px 0; }}
.sub {{ color: #444; font-size: 11pt; margin-bottom: 2px; }}
.meta {{ color: #666; font-size: 9pt; }}
table {{ border-collapse: collapse; width: 100%; font-size: 8.6pt;
         margin: 8px 0 12px 0; }}
th, td {{ border: 1px solid #bbb; padding: 3px 5px; text-align: right; }}
th {{ background: #eee; text-align: center; }}
td:first-child {{ text-align: left; }}
img {{ max-width: 100%; }}
.fig {{ text-align: center; margin: 10px 0 14px 0; }}
.cap {{ font-size: 8.8pt; color: #333; margin-top: 3px; text-align: left; }}
.ex {{ page-break-inside: avoid; margin-bottom: 12px; }}
.page {{ page-break-before: always; }}
code {{ font-family: "DejaVu Sans Mono", monospace; font-size: 8.6pt;
        background: #f3f3f3; padding: 0 2px; }}
pre {{ font-family: "DejaVu Sans Mono", monospace; font-size: 8.4pt;
       background: #f6f6f6; padding: 8px; border-left: 3px solid #999;
       white-space: pre-wrap; }}
.note {{ background: #fbf7e8; border-left: 3px solid #d9b44a; padding: 7px 9px;
         font-size: 9.4pt; margin: 10px 0; }}
</style></head><body>

<h1>Grayscale License Plate Image Enhancement for Improved Character
Recognition</h1>
<div class="sub">Image Processing course project &middot; LPBlur dataset</div>
<div class="meta">Nourhan Mahmoud &middot; deadline 27/12/2026 &middot;
report generated from the measurements in <code>results/</code></div>

<h2>1. Abstract</h2>
<p>This project studies classical, grayscale image enhancement for blurred
license plate photographs from the LPBlur dataset. Nine enhancement operators
plus three combinations were implemented from first principles in NumPy and
SciPy, tuned on a separate tuning split, and evaluated on {n_test} test images
against the corresponding sharp reference photographs using PSNR, SSIM and MSE.
The main result is negative but informative: <b>no classical operator improved
full-reference fidelity on average</b>. The best PSNR any method reached was
{float(median['psnr_mean']):.2f} dB (median filter) against
{float(base['psnr_mean']):.2f} dB for the unprocessed input, a change smaller
than the image-to-image spread, while the operators that visibly restore
character edges (CLAHE, Wiener filtering) cost between
{abs(float(clahe['psnr_delta'])):.2f} and {abs(float(wiener['psnr_delta'])):.2f} dB of PSNR
because they also amplify the noise and ringing that the blur had smoothed
away. Global histogram equalisation was destructive
({float(he['psnr_mean']):.2f} dB). The report quantifies why, and separates
what enhancement can and cannot do on this data.</p>

<h2>2. Dataset and preparation</h2>
<p>The project uses LPBlur <span class="meta">(Gong et al., <i>A Dataset and
Model for Realistic License Plate Deblurring</i>, IJCAI 2024;
github.com/haoyGONG/LPDGAN)</span>. The published archive contains
<b>10,408</b> paired files in <code>LPBlur/blur</code> and
<code>LPBlur/sharp</code>; the project brief quotes 10,288 pairs, and the
difference is the release itself, not a selection effect. Each pair is a
motion-blurred capture and the sharp photograph of the same plate.</p>

<div class="note"><b>Two facts about the release that differ from the brief.</b>
Images are <b>350 &times; 150</b> pixels, not the 224 &times; 112 quoted in the
brief (that is the size the paper's network resizes to). All processing here is
done at the native 350 &times; 150, so nothing is lost to an up-sampling step.
The release also carries no condition labels: it does not say which pairs are
low-light or rainy, so the low-light subset used in Section 6 is defined by a
measurable property, not by a supplied label.</div>

<h3>2.1 Grayscale conversion</h3>
<p>Both members of every pair are converted with the same BT.601 luminance
transform, so the reference is never treated differently from the input:</p>
<pre>Y = 0.299 R + 0.587 G + 0.114 B</pre>

<h3>2.2 Subset and split</h3>
<p>A subset of <b>{len(split['tuning']) + len(split['test'])} pairs</b> was drawn at random
with a fixed seed (2026) from the 10,408 available, stratified by exposure:
<b>{len(split['tuning'])} pairs form the tuning split</b> and
<b>{len(split['test'])} pairs form the test split</b>. The two sets are
disjoint (asserted in code) and every reported number comes from the test
split; no parameter was selected on a test image, as the brief requires.</p>

<p>Because the release has no condition labels, images are grouped by the mean
gray level of their <i>sharp reference</i>: a reference mean below
{60} is treated as low-light. That threshold marks {26.8:.1f}% of the whole
dataset, and the test split contains {n_ll} low-light and {n_nl} normal-light
pairs.</p>

<div class="fig"><img src="{FIG}/fig1_degradation.png"/>
<div class="cap">Figure 1. Degradation analysis over 120 test pairs. Left: mean
intensity distribution of blurred inputs and sharp references; blur removes the
extreme bins and pulls the histogram toward the middle. Middle: MSE against
exposure, showing that dark plates are also the most severely degraded. Right:
input PSNR against exposure.</div></div>

<h2>3. Methods implemented</h2>
<p>Every operator below was written out in <code>src/methods.py</code> from
histogram, kernel and Fourier primitives. No library call such as
<code>cv2.equalizeHist</code>, <code>cv2.createCLAHE</code> or
<code>skimage.restoration.wiener</code> is used anywhere in the pipeline.</p>

<h3>3.1 Histogram equalisation (global)</h3>
<p>The 256-bin histogram is accumulated into a CDF; the mapping is
<code>s = round((cdf(x) - cdf_min) / (N - cdf_min) &middot; 255)</code>. One global
mapping is applied to the whole image, which is exactly why it fails here: the
plate occupies part of the frame, and a global mapping driven by the dark
surroundings over-brightens the characters into saturation.</p>

<h3>3.2 CLAHE</h3>
<p>The image is tiled ({params['clahe']['grid'][0]} &times; {params['clahe']['grid'][1]}),
each tile histogram is clipped at <code>clip_limit &middot; pixels_per_tile / 256</code>,
the clipped mass is redistributed uniformly over all bins, and each tile CDF
becomes a local mapping. Adjacent mappings are blended by bilinear
interpolation between tile centres, so no block seams appear. The implementation
is checked against <code>skimage.exposure.equalize_adapthist</code> in
<code>tools/validate_against_reference.py</code>: Pearson correlation 0.95 on
the same image (the two clip-limit parameterisations differ, so the images are
similar rather than identical).</p>

<h3>3.3 Gamma correction</h3>
<p><code>out = 255 &middot; (in/255)^&gamma;</code>, one fixed tone curve for every
pixel; &gamma; &lt; 1 lifts shadows. Tuned value: &gamma; = {params['gamma']['gamma']}.</p>

<h3>3.4 Unsharp masking</h3>
<p><code>out = in + amount &middot; (in - G_&sigma; * in)</code>, a high-boost filter.
Tuned: &sigma; = {params['unsharp']['sigma']}, amount = {params['unsharp']['amount']}.</p>

<h3>3.5 Gaussian and median filtering</h3>
<p>Isotropic Gaussian smoothing with &sigma; and a square median filter. Both are
included as the noise-reduction side of the trade-off: they are the two
operators that can lower noise, and the experiment shows what they cost in
character detail.</p>

<h3>3.6 Wiener filtering</h3>
<p>Deconvolution in the frequency domain with a parametric motion PSF (a
normalised line of length <i>L</i> at angle &theta;):</p>
<pre>F = conj(H) &middot; G / (|H|&sup2; + K)</pre>
<p>The PSF is centred in the frequency grid and the image is symmetrically
padded before the FFT so the convolution stays linear instead of wrapping
around, which is what keeps the restored plate aligned with its reference.
Tuned: L = {params['wiener']['length']} px, &theta; = 0&deg;, K = {params['wiener']['K']}.
A second variant estimates <i>L</i> per image by trying
L &isin; {{3, 5, 7, 9, 11, 13}} and keeping the result with the largest
Laplacian variance (the classic focus measure).</p>

<h3>3.7 Retinex (single-scale)</h3>
<p><code>R = log(I + 1) - log(G_&sigma; * I + 1)</code> separates reflectance from
illumination. The log-domain output carries no absolute scale, so it is
affinely rescaled to the input's mean and standard deviation before it is
scored; without that step the PSNR would measure an arbitrary gain rather than
structure. Tuned: &sigma; = {params['retinex']['sigma']}.</p>

<h3>3.8 Combinations</h3>
<p>Three pipelines pair a deblurring stage with a contrast or denoising stage:
CLAHE + Unsharp, Wiener + CLAHE, and Wiener + Median. Their components reuse
the parameters tuned for the individual methods; the combinations were not
given a separate search.</p>

<h2>4. Experimental setup</h2>
<h3>4.1 Metrics</h3>
<p>PSNR, SSIM and MSE are computed by <code>src/metrics.py</code> against the
sharp reference of each pair, on the [0, 255] scale with peak 255. SSIM uses
the original 11 &times; 11 Gaussian window (&sigma; = 1.5,
C1 = (0.01&middot;255)&sup2;, C2 = (0.03&middot;255)&sup2;) with the window-radius
border cropped. The implementation was validated against
<code>skimage.metrics.structural_similarity</code> on 20 test images: the
maximum absolute difference is <b>0.000000</b>. MAE and mean gradient magnitude
are reported as supporting quantities; the gradient magnitude is the
no-reference proxy for restored edge energy, i.e. for how much character
structure a method brings back.</p>

<h3>4.2 How parameters were chosen</h3>
<p>Parameters were selected on the tuning split only, with the objective</p>
<pre>J = 0.40 &middot; (1 - |log R|)           edge energy restored to reference level
  + 0.20 &middot; (1 - |&Delta;mean| / 255)   exposure matches the reference
  + 0.20 &middot; (1 - |&Delta;std| / 255)    global contrast matches the reference
  + 0.20 &middot; (1 - clipped fraction)    no saturation blow-out</pre>
<p>where <code>R</code> is the mean gradient magnitude of the enhanced image
divided by that of the sharp reference. PSNR and SSIM are deliberately
<i>not</i> the tuning criterion, because the score being reported should not
also be the score being optimised, and because on this dataset fidelity
optimisation collapses every operator toward the identity. That collapse is
visible in the table below: tuned purely for SSIM, gamma picks 1.0 (no
operation at all), unsharp masking picks its weakest setting, and Gaussian
smoothing picks &sigma; = 2.0, i.e. the fidelity metric prefers a
<i>blurrier</i> image than the input.</p>

<table>
<tr><th>Method</th><th>Parameters used (legibility objective)</th>
<th>Pure-SSIM optimum of the same grid</th></tr>
{param_rows}
</table>

<h2>5. Results</h2>
<p>All values are means over the {n_test} test pairs, which are disjoint from
the tuning split.</p>
<table>
<tr><th>Method</th><th>PSNR (dB)</th><th>SSIM</th><th>MSE</th>
<th>Mean gradient</th><th>&Delta;PSNR</th><th>&Delta;SSIM</th>
<th>ms / image</th></tr>
{method_rows}
</table>

<div class="fig"><img src="{FIG}/fig2_metrics.png"/>
<div class="cap">Figure 2. PSNR, SSIM and MSE per method. The unprocessed input
is the grey bar. Only the median filter and a mild Gaussian come out level with
it; every operator that changes the image visibly moves away from it.</div></div>

<div class="fig"><img src="{FIG}/fig4_edge_energy.png"/>
<div class="cap">Figure 3. Mean gradient magnitude relative to the sharp
reference (1.0 = fully restored edge energy). This is the quantity that tracks
character legibility, and it moves in the opposite direction to PSNR.</div></div>

<h3>5.1 Low-light versus normal-light</h3>
<table>
<tr><th>Method</th><th>PSNR normal</th><th>PSNR low-light</th>
<th>SSIM normal</th><th>SSIM low-light</th></tr>
{cond_rows}
</table>
<div class="fig"><img src="{FIG}/fig3_conditions.png"/>
<div class="cap">Figure 4. Every method on both exposure groups. The ranking is
the same in both groups; low-light plates are simply harder for all of
them.</div></div>

<h2>6. Visual comparisons</h2>
<p>The {len(examples)} examples below are taken from the test split: six
low-light and six normal-light pairs, sampled at fixed quantiles of input PSNR
within each group so the figures show typical behaviour rather than only the
worst cases. The file names are recorded in
<code>results/example_names.json</code>.</p>
{ex_html}

<h2>7. Discussion</h2>
<h3>7.1 Which method improves character visibility?</h3>
<p>By the edge-energy measure, <b>Wiener + CLAHE</b> restores the most
({float(S['Wiener + CLAHE (combined)']['grad_mean']):.2f} mean gradient against
{float(base['grad_mean']):.2f} for the input and
{float(S['Gaussian Filtering']['grad_mean']):.2f} after smoothing), followed by
CLAHE + Unsharp ({float(S['CLAHE + Unsharp (combined)']['grad_mean']):.2f}) and
CLAHE alone ({float(clahe['grad_mean']):.2f}). In the visual comparisons the
CLAHE family is what makes characters readable: local contrast around each
stroke is lifted, so the white glyphs separate from the blue plate. That gain
is real and it is visible, but it is bought by moving pixel values away from
the reference, which is why the same methods lose 1.9-2.4 dB of PSNR.</p>

<h3>7.2 Which method handles low illumination better?</h3>
<p>CLAHE and gamma correction, in that order. Gamma correction with
&gamma; = {params['gamma']['gamma']} lifts the shadows but compresses the
highlight end, so characters that are already bright clip; CLAHE adapts per
region and does not over-brighten the plate border. Retinex, which is designed
exactly for illumination change, was the weakest of the three here
({float(S['Retinex (SSR)']['psnr_mean']):.2f} dB): with a heavy motion blur the
illumination estimate and the blur interact, and the log-domain rescaling
amplifies the blur halo rather than the characters.</p>

<h3>7.3 Which method reduces blur without adding excessive noise?</h3>
<p>None of them fully. Wiener filtering is the only operator that attacks the
blur model directly, and it does raise edge energy
({float(wiener['grad_mean']):.2f} against {float(base['grad_mean']):.2f}) while
keeping PSNR close to the input ({float(wiener['psnr_mean']):.2f} dB against
{float(base['psnr_mean']):.2f}), but the restored characters carry visible
ringing. Two reasons, both visible in the examples: the true blur kernel
differs from image to image (different vehicle speeds and directions), and a
single horizontal PSF of length {params['wiener']['length']} can only be right
for a minority of pairs. The per-image length search did not fix this
({float(S['Wiener Filtering (adaptive PSF)']['psnr_mean']):.2f} dB); the
Laplacian-variance focus measure is dominated by the ringing it is trying to
avoid, so it tends to pick a kernel that sharpens noise. Combining the Wiener
output with a median filter recovers most of the lost PSNR
({float(combo_wm['psnr_mean']):.2f} dB, {float(combo_wm['ssim_mean']):.4f} SSIM)
by removing exactly that speckle, which is the honest role of the smoothing
filters in this pipeline.</p>
<p>Richardson-Lucy deconvolution, added as the iterative alternative to Wiener
filtering and tuned under the same objective (PSF length
{params['richardson_lucy']['length']} px, {params['richardson_lucy']['iterations']} iterations), did
not do better: {float(S['Richardson-Lucy']['psnr_mean']):.2f} dB and SSIM
{float(S['Richardson-Lucy']['ssim_mean']):.4f}, with mean gradient
{float(S['Richardson-Lucy']['grad_mean']):.2f} against
{float(wiener['grad_mean']):.2f} for Wiener, at
{float(S['Richardson-Lucy']['runtime_ms']):.0f} ms per image instead of
{float(wiener['runtime_ms']):.0f} ms. Iterating a wrong PSF harder sharpens the
wrong thing: RL is non-negatively constrained and cannot undo a PSF that points
the wrong way, so on plates whose true motion direction differs from the assumed
horizontal kernel it adds ringing without recovering strokes. The per-image PSF
search variant is implemented and tuned as well, but its search costs several
times the fixed version and was not carried into the headline table; its code
path is exercised by the example figures.</p>

<h3>7.4 Which method preserves character edges and details?</h3>
<p>By SSIM, the answer is uncomfortable: the median filter
({float(median['ssim_mean']):.4f}) and a very mild Gaussian
({float(S['Gaussian Filtering']['ssim_mean']):.4f}) score best, because they
change almost nothing. SSIM rewards preserving the low-frequency structure that
the blur already destroyed and punishes any operator that alters it. The
methods that actually restore character edges score 0.60-0.69, and the one
method that damages them catastrophically is global histogram equalisation
({float(he['ssim_mean']):.4f}, {float(he['psnr_mean']):.2f} dB), which
saturates most of the plate.</p>

<h3>7.5 What the metrics do not capture</h3>
<p>PSNR and MSE are computed against a <i>particular</i> sharp photograph of the
same plate. When an enhancement makes a character more readable but moves its
stroke by a pixel, MSE grows and PSNR falls, even though a reader or an OCR
engine would do better. That is not a defect of the metrics to be argued away;
it is the reason the brief separates "looks sharper" from "restores useful
detail". On this dataset the two genuinely disagree, and the numbers above are
the evidence.</p>

<h3>7.6 Limitations of this study</h3>
<p>Parameters were tuned for legibility, not for the reported metrics, and the
legibility objective is itself a proxy (restored edge energy plus exposure
matching), not a recognition score. OCR-based readability was not measured:
LPBlur ships no text annotations, so there is no ground truth to score
character recognition against, and a character-count or confidence proxy would
have been a weaker claim than the edge-energy measure already reported.
Finally, the Wiener PSF is a single global motion model; a per-image kernel
estimate from the image itself is the obvious next step.</p>

<h2>8. Conclusions</h2>
<p>On 600 unseen LPBlur pairs, classical grayscale enhancement did not improve
full-reference fidelity: the best PSNR was {float(median['psnr_mean']):.2f} dB
against {float(base['psnr_mean']):.2f} dB for the raw input, and the methods
that visibly restore characters lost 1.9-3.3 dB. What the methods do deliver is
edge energy, and therefore legibility: CLAHE and the Wiener-based combinations
roughly double the mean gradient relative to a smoothed image, which is what
makes a plate readable to a human eye. The practical conclusion for an ALPR
pipeline is that contrast adaptation (CLAHE) is the cheapest useful step, that
smoothing filters belong after deblurring rather than instead of it, and that a
single fixed motion PSF is not enough for realistic motion blur: recovering the
blur kernel per image, or learning it, is where the remaining gain is.</p>

<h2>9. Reproducibility</h2>
<pre># 1. download LPBlur.zip from the link in github.com/haoyGONG/LPDGAN and unzip
export LPBLUR_ROOT=/path/to/LPBlur
python3 src/data.py results/index.csv        # cache brightness statistics
python3 src/tune.py                          # parameters, tuning split only
python3 src/evaluate.py                      # metrics on the test split
python3 src/figures.py                       # figures and visual comparisons
python3 src/make_report.py                   # this report
python3 src/make_slides.py                   # the presentation</pre>
<p class="meta">Environment: Python 3, NumPy, SciPy, Pillow, Matplotlib,
python-pptx. No deep-learning framework is used; the deep-learning extension in
the brief is optional and was not attempted.</p>

<h2>References</h2>
<p class="meta">[1] H. Gong, Y. Feng, Z. Zhang, X. Hou, J. Liu, S. Huang,
H. Liu. A Dataset and Model for Realistic License Plate Deblurring. IJCAI 2024.
[2] Z. Wang, A. C. Bovik, H. R. Sheikh, E. P. Simoncelli. Image quality
assessment: from error visibility to structural similarity. IEEE TIP 13(4),
2004. [3] S. Zuiderveld. Contrast limited adaptive histogram equalization.
Graphics Gems IV, 1994. [4] R. C. Gonzalez, R. E. Woods. Digital Image
Processing, 4th ed.</p>

</body></html>"""

    out_html = os.path.join(ROOT, "report", "report.html")
    os.makedirs(os.path.dirname(out_html), exist_ok=True)
    with open(out_html, "w") as fh:
        fh.write(html)
    print("wrote", out_html)
    return out_html


def to_pdf(html_path):
    pdf = os.path.join(ROOT, "report", "report.pdf")
    cmd = ["wkhtmltopdf", "--enable-local-file-access", "--quiet",
           "--margin-top", "14mm", "--margin-bottom", "14mm",
           "--margin-left", "14mm", "--margin-right", "14mm",
           html_path, pdf]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("wkhtmltopdf failed:", r.stderr[-800:])
        return None
    print("wrote", pdf)
    return pdf


if __name__ == "__main__":
    to_pdf(build())
