"""Build the presentation (PPTX) from the measured results."""

import csv
import json
import os

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, "results", "figures")


def read_csv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def add_bullets(slide, items, top=1.5, height=4.6, size=16):
    tf = slide.shapes.add_textbox(Inches(0.7), Inches(top), Inches(8.6),
                                  Inches(height)).text_frame
    tf.word_wrap = True
    first = True
    for item in items:
        level = 0
        if isinstance(item, tuple):
            item, level = item
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.text = ("\u2022 " if level == 0 else "\u2013 ") + item
        p.level = level
        p.font.size = Pt(size if level == 0 else size - 2)
    return tf


def title_slide(prs, title, subtitle):
    s = prs.slides.add_slide(prs.slide_layouts[0])
    s.shapes.title.text = title
    s.placeholders[1].text = subtitle
    s.shapes.title.text_frame.paragraphs[0].font.size = Pt(34)
    return s


def content_slide(prs, title, items, notes="", size=16):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    s.shapes.title.text = title
    s.shapes.title.text_frame.paragraphs[0].font.size = Pt(28)
    add_bullets(s, items, size=size)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def image_slide(prs, title, img, caption="", notes="", width=11.6, top=1.45):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    s.shapes.title.text = title
    s.shapes.title.text_frame.paragraphs[0].font.size = Pt(26)
    s.shapes.add_picture(os.path.join(FIG, img), Inches(0.35), Inches(top),
                         width=Inches(width))
    if caption:
        tb = s.shapes.add_textbox(Inches(0.5), Inches(6.55), Inches(12.3),
                                  Inches(0.8)).text_frame
        tb.word_wrap = True
        tb.text = caption
        tb.paragraphs[0].font.size = Pt(11)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def table_slide(prs, title, rows, notes=""):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    s.shapes.title.text = title
    s.shapes.title.text_frame.paragraphs[0].font.size = Pt(26)
    shape = s.shapes.add_table(len(rows), 5, Inches(0.5), Inches(1.5),
                               Inches(12.3), Inches(0.4 * len(rows)))
    tbl = shape.table
    widths = [4.6, 1.9, 1.9, 1.9, 2.0]
    for i, w in enumerate(widths):
        tbl.columns[i].width = Inches(w)
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = tbl.cell(r, c)
            cell.text = str(val)
            for p in cell.text_frame.paragraphs:
                p.font.size = Pt(12 if r else 12)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def main():
    summ = {r["method"]: r for r in read_csv(os.path.join(ROOT, "results/summary.csv"))}
    params = json.load(open(os.path.join(ROOT, "results/params.json")))
    base = summ["blur (input)"]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    title_slide(prs, "Grayscale License Plate Image Enhancement",
                "Classical enhancement on the LPBlur dataset\n"
                "Image Processing course project \u2014 Nourhan Mahmoud")

    content_slide(prs, "The problem", [
        "ALPR cameras capture plates that are blurred, dark and low-contrast",
        "LPBlur: 10,408 paired blurred / sharp license plate photographs",
        "Question: do classical grayscale enhancement techniques actually help?",
        ("Four techniques implemented from scratch, three more for comparison", 1),
        ("Tuned on a tuning split, measured on a disjoint test split", 1),
        "Answer: they change what you can read, not what PSNR says",
    ], notes="One sentence framing: this project measures the gap between "
             "'looks sharper' and 'restores useful detail'.")

    image_slide(prs, "Dataset: LPBlur", "fig1_degradation.png",
                "Left: blurred inputs lose the dark and bright bins. Middle: "
                "darker plates are also the most degraded. Right: input PSNR "
                "against exposure. 350x150 px, grayscale via BT.601.",
                notes="Note the two discrepancies with the brief: 10,408 pairs "
                      "in the release (brief says 10,288) and 350x150 images "
                      "(brief says 224x112, which is the paper's network input).")

    content_slide(prs, "Preparation and split", [
        "Grayscale: Y = 0.299R + 0.587G + 0.114B, same transform for both members of a pair",
        "Subset: 1,100 pairs drawn with a fixed seed, stratified by exposure",
        ("500 pairs: tuning only", 1),
        ("600 pairs: test only \u2014 every number in this deck", 1),
        "Low-light defined by measurement (reference mean < 60), because the release has no condition labels",
        "Splits asserted disjoint in code",
    ], notes="Emphasise the brief's constraint: no test image was used for tuning.")

    content_slide(prs, "Methods (implemented from first principles)", [
        "Contrast: global histogram equalisation, CLAHE, gamma correction",
        "Deblurring: Wiener filtering with a parametric motion PSF, plus a per-image PSF search",
        "Edge enhancement: unsharp masking",
        "Noise: Gaussian and median filtering",
        "Illumination: single-scale Retinex",
        "Combinations: CLAHE+Unsharp, Wiener+CLAHE, Wiener+Median",
        ("No cv2.equalizeHist / createCLAHE / skimage.wiener anywhere", 1),
    ], notes="SSIM was validated against skimage: max difference 0.000000 on 20 images.")

    content_slide(prs, "Tuning protocol", [
        "Objective (tuning split only): restored edge energy, exposure match, contrast match, no clipping",
        "PSNR/SSIM are deliberately NOT the tuning criterion",
        "Reason: tuned for SSIM, the operators collapse to the identity",
        ("gamma = 1.0 (no operation), unsharp at its weakest setting", 1),
        ("Gaussian sigma = 2.0 \u2014 the metric prefers a blurrier image than the input", 1),
        "Selected: CLAHE clip 1.0 / 8x8, gamma 0.8, unsharp sigma 2.0 amount 2.0, Wiener L=7 K=0.01",
    ], notes="This is the methodological point of the project: separate the "
             "criterion you tune on from the score you report.")

    table_slide(prs, "Results on 600 unseen pairs", [
        ["Method", "PSNR (dB)", "SSIM", "MSE", "dPSNR"],
        ["Blurred input", "%.2f" % float(base["psnr_mean"]),
         "%.4f" % float(base["ssim_mean"]), "%.0f" % float(base["mse_mean"]), "-"],
        ["Median filter", "%.2f" % float(summ["Median Filtering"]["psnr_mean"]),
         "%.4f" % float(summ["Median Filtering"]["ssim_mean"]),
         "%.0f" % float(summ["Median Filtering"]["mse_mean"]),
         "%+.2f" % float(summ["Median Filtering"]["psnr_delta"])],
        ["CLAHE", "%.2f" % float(summ["CLAHE"]["psnr_mean"]),
         "%.4f" % float(summ["CLAHE"]["ssim_mean"]),
         "%.0f" % float(summ["CLAHE"]["mse_mean"]),
         "%+.2f" % float(summ["CLAHE"]["psnr_delta"])],
        ["Wiener", "%.2f" % float(summ["Wiener Filtering"]["psnr_mean"]),
         "%.4f" % float(summ["Wiener Filtering"]["ssim_mean"]),
         "%.0f" % float(summ["Wiener Filtering"]["mse_mean"]),
         "%+.2f" % float(summ["Wiener Filtering"]["psnr_delta"])],
        ["Wiener + Median", "%.2f" % float(summ["Wiener + Median (combined)"]["psnr_mean"]),
         "%.4f" % float(summ["Wiener + Median (combined)"]["ssim_mean"]),
         "%.0f" % float(summ["Wiener + Median (combined)"]["mse_mean"]),
         "%+.2f" % float(summ["Wiener + Median (combined)"]["psnr_delta"])],
        ["Histogram EQ", "%.2f" % float(summ["Histogram Equalization"]["psnr_mean"]),
         "%.4f" % float(summ["Histogram Equalization"]["ssim_mean"]),
         "%.0f" % float(summ["Histogram Equalization"]["mse_mean"]),
         "%+.2f" % float(summ["Histogram Equalization"]["psnr_delta"])],
    ], notes="Headline: no classical operator improves fidelity on average. "
             "Full table of all 13 rows in the report.")

    image_slide(prs, "PSNR, SSIM and MSE per method", "fig2_metrics.png",
                "The grey bar is the unprocessed input. Only the median filter "
                "and a mild Gaussian come out level with it.",
                width=11.0, top=1.35)

    image_slide(prs, "The metric that tracks legibility", "fig4_edge_energy.png",
                "Mean gradient magnitude relative to the sharp reference "
                "(1.0 = fully restored). It moves opposite to PSNR: the methods "
                "that make characters readable are the ones that lose fidelity.",
                width=8.2, top=1.4)

    image_slide(prs, "Example 1: low-light plate", "example_01.png",
                "Blurred input, sharp reference, then every method with its "
                "PSNR and SSIM against the reference.", width=11.4, top=1.35)

    image_slide(prs, "Example 2: normal-light plate", "example_08.png",
                "Same layout. 12 such figures are in the report and in the "
                "repository.", width=11.4, top=1.35)

    content_slide(prs, "What each technique is good and bad at", [
        "Histogram equalisation: unusable alone \u2014 a global mapping driven by the dark surroundings saturates the plate (11.1 dB)",
        "CLAHE: best contrast-per-effort, handles low light, costs ~1.9 dB PSNR",
        "Gamma: cheap shadow lift, but clips the bright characters",
        "Unsharp masking: raises edge energy, amplifies noise and blur halo",
        "Wiener: the only true deblurrer; ringing when the assumed PSF is wrong",
        "Richardson-Lucy (added, 30 iterations, L=11): 23.02 dB, no better than Wiener - iterating a wrong PSF sharpens the wrong thing",
        "Gaussian / median: not enhancement here \u2014 useful only after deblurring (Wiener+Median recovers most of Wiener's PSNR)",
    ], size=15)

    content_slide(prs, "Conclusions", [
        "On 600 unseen pairs, no classical method improved full-reference fidelity",
        ("best PSNR 23.33 dB (median) vs 23.32 dB input \u2014 within the image-to-image spread", 1),
        "What they do deliver is edge energy, and therefore legibility",
        "Practical reading: CLAHE is the cheapest useful step; smoothing belongs after deblurring",
        "A single fixed motion PSF is not enough for realistic motion blur",
        ("per-image kernel estimation, or learning it, is where the remaining gain is", 1),
        "Reported metrics and perceived readability genuinely disagree on this dataset",
    ], notes="Close on the brief's own framing: not simply sharper, but useful "
             "detail restored while noise is controlled.")

    content_slide(prs, "Reproducibility", [
        "Code, figures, metric tables and report: GitHub repository",
        "python3 src/data.py \u2192 src/tune.py \u2192 src/evaluate.py \u2192 src/figures.py",
        "Every number in this deck comes from results/*.csv of an actual run",
        "Environment: NumPy, SciPy, Pillow, Matplotlib, python-pptx \u2014 no deep learning",
    ], notes="Point at the README for the exact commands.")

    out = os.path.join(ROOT, "report", "presentation.pptx")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    prs.save(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
