# Archery Target – Largest Ellipse Detector

This tool detects the largest circular/elliptical ring of an archery target in a photo, robustly ignoring arrows and background clutter. It can rectify the target to a centered, circular view, save a crop from the original image, render debug overlays, and emit a per‑image fit report with quantitative metrics.

File: `largest_ellipse.py`

---

## Quick Start

- Minimal:
  - `python largest_ellipse.py --input 'source_images/*.{jpg,jpeg,png}' --out_dir rectified_simple`
- Recommended baseline:
  - `python largest_ellipse.py --input 'source_images/*.{jpg,jpeg,png}' --out_dir rectified_simple --clahe --edge_contrast_scale 1.10 --edge_grad_quantile 0.55 --min_cc_area 120 --radial_cos 0.35 --debug --save_report`
- Enhancement (brightness/contrast/saturation):
  - `python largest_ellipse.py --input 'source_images/*.{jpg,jpeg,png}' --out_dir rectified_simple --enhance --debug`

Outputs per image:
- `<base>_rectified_<size>.png` – centered circular rectification
- `<base>_crop.png` – original-image crop around detected ellipse
- `<base>_debug.png` – overlay (edges, suppressed lines, chosen ellipse, radial center)
- `<base>_report.json` – metrics and settings for the fit

---

## Environment Setup

- Requirements:
  - Python 3.9+ (3.10/3.11 recommended)
  - pip 23+ (upgrade with `python -m pip install --upgrade pip`)
  - Optional: `jq` (helps summarize JSON reports)

- Create and activate a virtual environment (recommended)
  - macOS/Linux:
    - `python -m venv .venv`
    - `source .venv/bin/activate`
  - Windows (PowerShell):
    - `py -3 -m venv .venv`
    - `.venv\\Scripts\\Activate.ps1`

- Install dependencies (choose one OpenCV build)
  - Headless (no GUI windows; fastest, recommended):
    - `pip install -U numpy opencv-contrib-python-headless`
  - With GUI (if you need `cv2.imshow` windows):
    - `pip install -U numpy opencv-contrib-python`

Notes
- If you previously installed a different OpenCV build, uninstall it first to avoid conflicts:
  - `pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless`
- The code writes images to disk; no GUI is required.
- Keep `.venv/` out of version control (add to `.gitignore`).

---

## Purpose

- Detect the largest ring of an archery target under perspective, arrows, and clutter.
- Prefer the outermost valid ellipse and ignore small inner circles/holes.
- Provide a high‑quality rectified view for downstream scoring/analysis.

---

## Pipeline Explained Simply

This is what the program does, in plain language, and why each step matters.

- Make the picture easier to read: Optionally boost brightness/contrast/saturation and local contrast so the painted rings stand out from shadows and paper. Helps every later step see clearer edges. (Flags: `--enhance`, `--clahe`)

- Work at a sensible size: Resize very large photos so thresholds behave consistently, without throwing away detail. Keeps the process fast and stable. (Flag: `--max_side`)

- Find likely edges: Look for sudden color/brightness changes that usually mark ring boundaries. We also thicken and clean edges so they’re continuous. Goal: build a clean outline of circles without noise. (Flags: `--edge_contrast_scale`, `--edge_grad_quantile`, `--min_cc_area`)

- Focus on the target, not the background: Prefer pixels that look like ring colors (red/blue/yellow) or white paper. This pushes asphalt, cardboard, and curtains out of consideration. (Disable with `--no_color_guidance` if needed.)

- Ignore straight arrows: Detect long straight lines (shafts, shadows) and remove them from analysis so they don’t bend the result. Rings are round; arrows are not. (Use `--keep_arrows` to skip if you’re testing.)

- Keep only circle‑like edges: Keep edges whose direction looks “radial” around the target center. This drops page edges and clutter that don’t radiate from the center like real rings do. (Flag: `--radial_cos`)

- Propose ring shapes: Build several ellipse guesses two ways: a robust guess from scattered edge points (RANSAC) and guesses from full contours. This covers both clean and messy images.

- Choose the biggest credible ring: From all guesses, pick the largest one that still looks like a real ring (not too skinny, not too small). This is almost always the outer ring we care about. (Flag: `--min_major_frac`)

- Straighten and center it: Warp the photo so the chosen ring becomes a perfect circle, centered in a square image with a controlled margin. You get a consistent, head‑on view for scoring. (Flags: `--rectify`, `--size`, `--margin`)

- Make results easy to check: Save a crop around the ring, a debug picture that shows used edges (yellow), ignored straight lines (purple), and the final ring (green), plus a small JSON file with quality numbers (for example: circularity and how much of the ring is visible). (Flags: `--debug`, `--save_report`)

---

## Key Technologies

- OpenCV (Python): Canny, Sobel, morphology, LSD line detector, HoughLinesP, `cv2.fitEllipse`, `findHomography`, `warpPerspective`, `warpAffine`.
- NumPy: array processing and geometry.
- Robust modeling: RANSAC ellipse seed + perimeter support gating.
- Color guidance: HSV ring mask (red/blue/yellow) + LAB paper/white mask.
- Diagnostics: JSON reports; debug overlays.

---

## Pipeline (Step‑by‑Step)

Below is the detection/rectification sequence with the controls you can tune. All flags are optional unless noted.

1) Pre‑Enhancement (optional)
- Function: `enhance_bcs(bgr, contrast, brightness, saturation, value)`
- Flags: `--enhance`, `--enh_contrast`, `--enh_brightness`, `--enh_saturation`, `--enh_value`
- Effect: Boosts brightness/contrast/saturation to help edges “pop”.

2) Resize + Pre‑Normalize
- Resize longest side to `--max_side` (default 1600).
- Convert to gray; optional `--clahe` (local contrast boost).

3) High‑Contrast Edge Map
- Function: `build_edges(gray, contrast_scale, grad_quantile, min_cc_area, ...)`
- Steps:
  - Unsharp mask → Canny (thresholds scaled by `contrast_scale`).
  - Morphology (close/open) + small dilation.
  - Gradient magnitude gating: keep only edges above `grad_quantile` (Sobel mag).
  - Remove small components (`min_cc_area`).
- Flags:
  - `--edge_contrast_scale` (>1 => require stronger edges; try 1.0–1.2)
  - `--edge_grad_quantile` (0..0.99; higher => keep only stronger edges)
  - `--min_cc_area` (px; removes speckles; try 80–300)

4) Color‑Guided ROI (default ON)
- Functions: `ring_hue_mask`, `paper_mask_light`
- Flag: `--no_color_guidance` to disable.
- Effect: Keeps ring hues (red/blue/yellow) and bright low‑chroma paper (white outer ring).

5) Arrow/Line Suppression
- Function: `suppress_arrows_with_mask(gray, edges)` (LSD + Hough fallback)
- Flags: `--ignore_arrows` (default ON), `--keep_arrows` to disable.
- Effect: Removes long straight segments (shafts/shadows) from the edge map.

6) Radial Edge Filter
- Function: `radial_edge_filter(gray, edges, center, cos_thresh)`
- Center: estimated from the color/paper mask moments; fallback to image center.
- Flag: `--radial_cos` (0..1). Higher => edges must align more with radial direction (typical 0.30–0.45).
- Effect: Suppresses non‑ring edges like page borders.

7) Candidate Generation
- RANSAC ellipse seed: `ransac_outer_ellipse` (robust to partial arcs & outliers)
  - Internal gates: `min_axis_ratio` (~0.30), `support_min` (~0.45).
  - Minimum size: `min_size_frac` = `--min_major_frac` × min(image side).
- Contour fit: `findContours` + `cv2.fitEllipse` per viable contour
  - Gates: `min_points` (~50), `min_area_frac` (≈0.0075–0.01), `--min_major_frac`, `min_axis_ratio` (≈0.35), optional support ≥ `support_thresh` (~0.55).
- Relaxed pass if empty: slightly looser Canny/gradient gates and dilation; re‑run both.
- Flag: `--min_major_frac` (default 0.12) rejects small inner rings/holes.

8) Selection
- Choose the largest valid ellipse by area proxy `w*h`.
- Record source: `ransac` or `contour` in the report.

9) Rectification + Crop
- `--rectify`:
  - `homography`: perimeter samples ellipse→circle (RANSAC), `warpPerspective`.
  - `affine`: rotate + anisotropic scale to circularize, then center/scale.
- Flags: `--size` (output side), `--margin` (fractional ring‑to‑border margin).
- Also saves an axis‑aligned crop from the original image around the ellipse.

10) Debug Overlay (visual diagnostics)
- Yellow = edges used after all gating; Purple = suppressed lines (arrows); Green = chosen ellipse & center; Cyan cross = radial center.
- `--elliptical_only`: show only edges that lie on concentric ellipses derived from the chosen ring.
- Controls: `--ring_count`, `--ellipse_band`.

11) Reporting
- JSON report includes:
  - selection_method/source, rectify mode, color guidance and line suppression flags
  - edge and line-mask pixel counts
  - metrics: `axis_ratio`, `support` (perimeter support), `perimeter_in_img` (fraction of visible perimeter), `center_offset_px`, `area_proxy`, ellipse parameters
- Flag: `--save_report` to emit `<base>_report.json`.

---

## Tuning Cookbook

- Outer red/blue rings missed:
  - Lower `--edge_contrast_scale` (→ 1.0–1.15) and `--edge_grad_quantile` (→ 0.50–0.60).
  - Add `--clahe` and/or `--enhance`.
  - Loosen `--radial_cos` (→ 0.25–0.30).
  - Ensure `--min_major_frac` is not too large.

- Too many tiny specks (background) in yellow overlay:
  - Raise `--min_cc_area` (e.g., 120–300).
  - Raise `--edge_grad_quantile` (0.65–0.75).
  - Keep color guidance ON (don’t pass `--no_color_guidance`).
  - Raise `--radial_cos` (0.38–0.45).

- Arrows still bias the fit:
  - Keep default (ignore arrows). If necessary, increase min line length/thickness in `_line_mask_lsd`/`_line_mask_hough` (code level).
  - Use `--elliptical_only` to verify the focus on ring edges.

- Partially cropped target:
  - Leave RANSAC enabled and `support_min` moderate (~0.45–0.55).
  - Avoid too‑high `--min_major_frac`.

---

## CLI Summary (selected)

- Required: `--input`, `--out_dir`
- Output sizing: `--size` (default 1024), `--margin` (default 0.04)
- Enhancement: `--enhance` [+ `--enh_contrast`, `--enh_brightness`, `--enh_saturation`, `--enh_value`]
- Edge gating: `--edge_contrast_scale`, `--edge_grad_quantile`, `--min_cc_area`
- ROI & geometry: `--no_color_guidance`, `--radial_cos`, `--min_major_frac`
- Arrows: `--ignore_arrows` (default), `--keep_arrows`
- Rectification: `--rectify {affine,homography}`
- Debug/report: `--debug`, `--elliptical_only`, `--ring_count`, `--ellipse_band`, `--save_report`

---

## Notes & Limitations

- Extreme lighting/shadows may still require `--enhance` and/or `--clahe`.
- Very strong perspective or heavy occlusions can challenge homography; the code falls back to affine rectification.
- If color guidance is disabled, consider raising `--edge_grad_quantile` and `--min_cc_area` to limit background edges.

---

## File Overview

- `largest_ellipse.py` – main CLI, detection pipeline, overlays, and reporting.
- Key functions:
  - `enhance_bcs`, `build_edges`, `ring_hue_mask`, `paper_mask_light`, `suppress_arrows_with_mask`, `radial_edge_filter`
  - `ransac_outer_ellipse`, `find_largest_ellipse`, `rectified_from_ellipse`
  - `make_debug_overlay`, `ellipse_metrics`


## Last CLI command used
For the sake of establishing best usage parameters, below is the latest, best performing command line used:
``` 
python largest_ellipse.py --input 'source_images/*.{jpg,jpeg,png}' --out_dir rectified_simple --size 1024 --margin 0.1 --debug --edge_contrast_scale 2 --edge_grad_quantile 0.7 --min_cc_area 2200 --radial_cos 0.40 --enhance --enh_contrast 1.2
```
