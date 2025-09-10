#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Minimal pipeline to detect edges and select the largest circular/elliptical shape,
with sanity checks, debug overlays, and optional rectification to a perfect circle.

Steps
- Load + optional resize (stabilize thresholds)
- Grayscale, denoise, optional CLAHE
- Edge enhance (unsharp) + Canny with auto thresholds
- Morphological closing + dilation (thicken edges)
- (Optional) suppress long straight lines (arrows) in the edge map
- Contours -> fitEllipse on viable contours -> filter by axis ratio and optional support
- Select largest ellipse by area proxy (w*h)
- Fallbacks: relax thresholds; if still none, use minEnclosingCircle on the largest contour
- Debug overlays: edges in yellow, chosen ellipse in green
- Crop around ellipse and optionally rectify to a circle (affine by default, homography optional)

Usage examples
  python largest_ellipse.py --input "holes/*.{jpg,jpeg,png}" --out_dir rectified_simple \
    --size 1024 --margin 0.04 --debug --rectify affine

  # Try homography rectification (falls back to affine if ill-conditioned)
  python largest_ellipse.py --input "holes/*.{jpg,jpeg,png}" --out_dir rectified_simple \
    --size 1024 --margin 0.04 --rectify homography --debug
\n+Notes
- Arrow suppression and robust RANSAC ellipse fitting are enabled by default to resist
  long straight arrows and partially cropped rings.
"""

import os, glob, math, argparse, json
import numpy as np
import cv2

# Re-applied: high-contrast edges, arrow suppression, color guidance, radial filter,
# RANSAC+support gating, fit report, and elliptical-only overlay.

# ---------------- Optional pre-enhancement (brightness/contrast/saturation) ----------------

def enhance_bcs(bgr, contrast=1.0, brightness=0.0, saturation=1.0, value=1.0):
    """Boost brightness/contrast/saturation/value (perceived brightness) before detection.
    - contrast: multiply RGB contrast via convertScaleAbs alpha
    - brightness: add offset in RGB via convertScaleAbs beta (0..255)
    - saturation: multiply S channel in HSV
    - value: multiply V channel in HSV
    """
    img = cv2.convertScaleAbs(bgr, alpha=float(contrast), beta=float(brightness))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[...,1] *= float(saturation)
    hsv[...,2] *= float(value)
    hsv[...,1] = np.clip(hsv[...,1], 0, 255)
    hsv[...,2] = np.clip(hsv[...,2], 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return out

# ---------------- File pattern helper (brace expansion) ----------------

def expand_brace_pattern(pat):
    if '{' not in pat or '}' not in pat:
        return [pat]
    start = pat.find('{')
    depth = 0
    end = -1
    for i in range(start, len(pat)):
        if pat[i] == '{': depth += 1
        elif pat[i] == '}':
            depth -= 1
            if depth == 0:
                end = i; break
    if end == -1:
        return [pat]
    prefix = pat[:start]
    body = pat[start+1:end]
    suffix = pat[end+1:]
    opts, buf, d = [], [], 0
    for ch in body:
        if ch == '{': d += 1; buf.append(ch)
        elif ch == '}': d -= 1; buf.append(ch)
        elif ch == ',' and d == 0:
            opts.append(''.join(buf)); buf = []
        else: buf.append(ch)
    opts.append(''.join(buf))
    out = []
    for opt in opts:
        out.extend(expand_brace_pattern(prefix + opt + suffix))
    return out

# ---------------- Core image ops ----------------

def resize_longest_side(img, max_side=1600):
    H, W = img.shape[:2]
    m = max(H, W)
    if m <= max_side:
        return img
    s = max_side / float(m)
    return cv2.resize(img, (int(round(W*s)), int(round(H*s))), interpolation=cv2.INTER_AREA)

def unsharp(gray, sigma=1.0, amount=1.4):
    blur = cv2.GaussianBlur(gray, (0,0), sigma)
    return cv2.addWeighted(gray, amount, blur, -(amount-1.0), 0)

def build_edges(gray, thicken=True, dilate_iter=1, contrast_scale=1.15,
                grad_quantile=0.60, min_cc_area=24, open_iter=1):
    """Build a high‑contrast edge map.
    - contrast_scale: >1 raises Canny thresholds (more contrast required).
    - grad_quantile: keep only edges with gradient magnitude above this quantile.
    - min_cc_area: remove tiny connected components (noise).
    - open_iter: optional opening to drop speckles before closing.
    """
    sharp = unsharp(gray, sigma=1.0, amount=1.4)
    # Canny with stricter thresholds
    v = np.median(sharp)
    lo = int(max(0, min(255, 0.33 * v * float(contrast_scale))))
    hi = int(max(0, min(255, 1.33 * v * float(contrast_scale))))
    edges = cv2.Canny(sharp, lo, hi)
    k = np.ones((5,5), np.uint8)
    if open_iter > 0:
        edges = cv2.morphologyEx(edges, cv2.MORPH_OPEN, k, iterations=int(open_iter))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k, iterations=2)
    if thicken and dilate_iter > 0:
        edges = cv2.dilate(edges, np.ones((3,3), np.uint8), iterations=int(dilate_iter))

    # Gradient magnitude gating (increase required contrast along edges)
    gx = cv2.Sobel(sharp, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(sharp, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    eidx = np.where(edges > 0)
    if eidx[0].size > 0:
        q = float(grad_quantile)
        q = max(0.0, min(0.99, q))
        thr = float(np.quantile(mag[eidx], q))
        edges = np.where(mag >= thr, edges, 0).astype(np.uint8)

    # Remove tiny connected components
    if min_cc_area > 0:
        num, labels, stats, _ = cv2.connectedComponentsWithStats(edges, connectivity=8)
        keep = np.zeros_like(edges)
        for i in range(1, num):
            if stats[i, cv2.CC_STAT_AREA] >= int(min_cc_area):
                keep[labels == i] = 255
        edges = keep
    return edges

# ---------------- Color masks (to focus on target rings) ----------------

def ring_hue_mask(bgr):
    """Binary mask of canonical ring hues (red/blue/yellow)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    red1 = cv2.inRange(hsv, (0,   90,  60), (10,  255, 255))
    red2 = cv2.inRange(hsv, (170, 90,  60), (180, 255, 255))
    blue = cv2.inRange(hsv, (90,  80,  60), (135, 255, 255))
    yellow = cv2.inRange(hsv, (18,  90,  80), (40,  255, 255))
    rings = cv2.bitwise_or(cv2.bitwise_or(red1, red2), cv2.bitwise_or(blue, yellow))
    rings = cv2.morphologyEx(rings, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8), iterations=1)
    return rings

def paper_mask_light(bgr):
    """Bright + low-chroma mask to include white outer ring and paper area."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)
    chroma = cv2.magnitude(A.astype(np.float32)-128.0, B.astype(np.float32)-128.0)
    chroma = cv2.normalize(chroma, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    m_bright  = cv2.threshold(L, 165, 255, cv2.THRESH_BINARY)[1]
    m_lowchr  = cv2.threshold(chroma, 45, 255, cv2.THRESH_BINARY_INV)[1]
    m = cv2.bitwise_and(m_bright, m_lowchr)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8), iterations=1)
    return m

def estimate_center_from_mask(mask, fallback_hw):
    """Return (cx,cy) from mask moments; fallback to image center if empty."""
    H, W = fallback_hw
    m = cv2.moments(mask, binaryImage=True)
    if m['m00'] > 1e-3:
        cx = m['m10']/m['m00']
        cy = m['m01']/m['m00']
        return float(cx), float(cy)
    return W/2.0, H/2.0

def radial_edge_filter(gray, edges, center, cos_thresh=0.25):
    """Keep edge pixels whose gradient orientation aligns with radial direction wrt center.
    This suppresses long straight arrows and non-ring edges.
    cos_thresh in [0..1]; higher keeps only strongly radial edges.
    """
    cx, cy = center
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx*gx + gy*gy) + 1e-6
    H, W = gray.shape[:2]
    xs, ys = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    rx = xs - float(cx)
    ry = ys - float(cy)
    rmag = np.sqrt(rx*rx + ry*ry) + 1e-6
    # Cosine of angle between gradient and radial vector
    cosang = (gx*rx + gy*ry) / (mag * rmag)
    cosang = np.abs(cosang)
    keep = (cosang >= float(cos_thresh)).astype(np.uint8) * 255
    return cv2.bitwise_and(edges, keep)

def _line_mask_lsd(gray, min_len_frac=0.12, thickness=5):
    H, W = gray.shape[:2]
    min_len = min(H, W) * float(min_len_frac)
    mask = np.zeros(gray.shape, np.uint8)
    try:
        lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        lines = lsd.detect(gray)[0]
    except Exception:
        lines = None
    if lines is not None:
        for l in lines:
            x1, y1, x2, y2 = l[0]
            if np.hypot(x2-x1, y2-y1) >= min_len:
                cv2.line(mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, thickness)
    return mask

def _line_mask_hough(edges, min_len_frac=0.12, thickness=5):
    H, W = edges.shape[:2]
    min_len = int(min(H, W) * float(min_len_frac))
    mask = np.zeros_like(edges)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=80,
                            minLineLength=min_len, maxLineGap=10)
    if lines is not None:
        for l in lines:
            x1, y1, x2, y2 = l[0]
            cv2.line(mask, (x1,y1), (x2,y2), 255, thickness)
    return mask

def suppress_arrows_with_mask(gray, edges, min_len_frac=0.12, thickness=5):
    """Build a line mask via LSD (fallback to Hough) and zero those edges."""
    mask = _line_mask_lsd(gray, min_len_frac=min_len_frac, thickness=thickness)
    if mask is None or mask.max() == 0:
        mask = _line_mask_hough(edges, min_len_frac=min_len_frac, thickness=thickness)
    out = edges.copy()
    out[mask > 0] = 0
    return out, mask

# ---------------- Ellipse helpers ----------------

def ellipse_support(ellipse, edge_img, n_samples=180, tol=1):
    (cx, cy), (w, h), angle_deg = ellipse
    if w <= 0 or h <= 0:
        return 0.0
    a, b = w/2.0, h/2.0
    theta = np.deg2rad(angle_deg)
    R = np.array([[np.cos(theta), -np.sin(theta)],
                  [np.sin(theta),  np.cos(theta)]], dtype=np.float32)
    H, W = edge_img.shape[:2]
    hits = 0
    ts = np.linspace(0, 2*np.pi, n_samples, endpoint=False)
    for t in ts:
        ex, ey = a*np.cos(t), b*np.sin(t)
        p = (R @ np.array([ex, ey]).astype(np.float32).reshape(2,1)).ravel()
        x = int(round(p[0] + cx)); y = int(round(p[1] + cy))
        if 0 <= x < W and 0 <= y < H:
            x0, x1 = max(0,x-tol), min(W-1,x+tol)
            y0, y1 = max(0,y-tol), min(H-1,y+tol)
            if np.any(edge_img[int(y0):int(y1)+1, int(x0):int(x1)+1] > 0):
                hits += 1
    return hits / float(len(ts))

def _ellipse_algebraic_distance(pt, ellipse):
    (cx, cy), (w, h), ang = ellipse
    if w <= 0 or h <= 0:
        return 1e9
    a = w/2.0; b = h/2.0
    c = math.cos(math.radians(ang)); s = math.sin(math.radians(ang))
    x = pt[0] - cx; y = pt[1] - cy
    xr =  c*x + s*y
    yr = -s*x + c*y
    return abs((xr/(a+1e-6))**2 + (yr/(b+1e-6))**2 - 1.0)

def ransac_outer_ellipse(edges, iterations=1200, inlier_tol=0.10, min_axis_ratio=0.30, min_size_frac=0.12, support_min=0.45):
    """
    Robustly fit the largest ellipse from an edge map using RANSAC.
    - inlier_tol is relative to major axis (fraction).
    - Returns best ellipse or None.
    """
    ys, xs = np.where(edges > 0)
    if xs.size < 200:
        return None
    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    H, W = edges.shape[:2]
    best = None
    best_inliers = -1
    rng = np.random.default_rng(1337)
    for _ in range(iterations):
        try:
            idx = rng.choice(pts.shape[0], size=5, replace=False)
        except ValueError:
            break
        sample = pts[idx].reshape(-1,1,2).astype(np.float32)
        try:
            ell = cv2.fitEllipse(sample)
        except cv2.error:
            continue
        (cx, cy), (w, h), ang = ell
        maj, minr = (w, h) if w >= h else (h, w)
        if maj < min_size_frac*min(H, W):
            continue
        if (minr/(maj+1e-6)) < min_axis_ratio:
            continue
        # Quick support check using perimeter sampling against edge map
        if ellipse_support(ell, edges, n_samples=180, tol=1) < support_min:
            continue
        tol = inlier_tol * maj
        d = np.abs(np.array([_ellipse_algebraic_distance(p, ell) for p in pts]))
        inliers = int((d < (tol/(maj+1e-6))).sum())
        if inliers > best_inliers:
            best_inliers = inliers
            best = ell
    return best

def find_largest_ellipse(img, use_clahe=False, suppress_lines=True,
                         min_area_frac=0.01, min_points=50, min_axis_ratio=0.35,
                         require_support=False, support_thresh=0.50,
                         relax_pass=True, use_ransac=True,
                         use_color_guidance=True, radial_cos_thresh=0.35,
                         edge_contrast_scale=1.15, edge_grad_quantile=0.60,
                         min_cc_area=24, min_major_frac=0.12):
    """Return best ellipse and details dict. May fall back to a circle if no ellipse found."""
    H0, W0 = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5,5), 0)
    if use_clahe:
        gray = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8)).apply(gray)

    # Build base edges with higher-contrast gating
    edges = build_edges(gray, thicken=True, dilate_iter=1,
                        contrast_scale=edge_contrast_scale,
                        grad_quantile=edge_grad_quantile,
                        min_cc_area=min_cc_area,
                        open_iter=0)
    line_mask = None
    # Optional color guidance to focus on target rings and white paper
    roi_mask = None
    if use_color_guidance:
        roi_mask = cv2.bitwise_or(ring_hue_mask(img), paper_mask_light(img))
        edges = cv2.bitwise_and(edges, edges, mask=roi_mask)
    # Suppress long straight arrows
    if suppress_lines:
        edges, line_mask = suppress_arrows_with_mask(gray, edges)
    # Radial filter using a coarse center estimate from color mask (or image center)
    if use_color_guidance and roi_mask is not None:
        cxcy = estimate_center_from_mask(roi_mask, gray.shape[:2])
    else:
        cxcy = (gray.shape[1]/2.0, gray.shape[0]/2.0)
    edges = radial_edge_filter(gray, edges, cxcy, cos_thresh=radial_cos_thresh)

    area_img = H0 * W0
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

    def collect_candidates(contours):
        cand = []
        for c in contours:
            if len(c) < min_points:
                continue
            area = abs(cv2.contourArea(c))
            if area < min_area_frac * area_img:
                continue
            if len(c) >= 5:
                ell = cv2.fitEllipse(c)
                (cx, cy), (w, h), _ = ell
                maj, minr = (w,h) if w>=h else (h,w)
                if maj <= 0 or minr <= 0:
                    continue
                # Drop very small ellipses that cannot be the target ring
                if maj < float(min_major_frac) * min(H0, W0):
                    continue
                axis_ratio = minr/(maj+1e-6)
                if axis_ratio < min_axis_ratio:
                    continue
                if require_support:
                    sup = ellipse_support(ell, edges, n_samples=180, tol=1)
                    if sup < support_thresh:
                        continue
                cand.append((ell, 'contour'))
        return cand

    candidates = []
    # Try robust RANSAC fit first (resists arrows and partial cropping)
    if use_ransac:
        ransac_ell = ransac_outer_ellipse(edges, min_size_frac=float(min_major_frac))
        if ransac_ell is not None:
            candidates.append((ransac_ell, 'ransac'))
    # Add contour-derived candidates
    candidates.extend(collect_candidates(cnts))

    # Relaxed pass if needed
    if not candidates and relax_pass:
        # Relax dilation, but keep contrast gating slightly looser
        edges2 = build_edges(gray, thicken=True, dilate_iter=2,
                             contrast_scale=max(1.0, edge_contrast_scale*0.9),
                             grad_quantile=max(0.45, edge_grad_quantile-0.1),
                             min_cc_area=max(12, int(min_cc_area*0.75)),
                             open_iter=0)
        if use_color_guidance and roi_mask is not None:
            edges2 = cv2.bitwise_and(edges2, edges2, mask=roi_mask)
        if suppress_lines:
            edges2, _ = suppress_arrows_with_mask(gray, edges2)
        edges2 = radial_edge_filter(gray, edges2, cxcy, cos_thresh=max(0.25, radial_cos_thresh-0.1))
        cnts2, _ = cv2.findContours(edges2, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        # Looser thresholds
        old_edges, edges = edges, edges2
        candidates = []
        if use_ransac:
            ransac_ell = ransac_outer_ellipse(edges2, min_size_frac=max(0.9*float(min_major_frac), 0.05))
            if ransac_ell is not None:
                candidates.append((ransac_ell, 'ransac'))
        candidates.extend(collect_candidates(cnts2))
        if not candidates:
            min_axis_ratio *= 0.90
            min_area_frac *= 0.5
            candidates = collect_candidates(cnts2)

    details = {"edges": edges, "method": "ellipse", "line_mask": line_mask, "center": cxcy}
    if candidates:
        # Pick largest by area proxy (w*h)
        def _area_proxy(e):
            (cx, cy), (w, h), _ = e
            return max(w,h) * min(w,h)
        best_pair = max(candidates, key=lambda p: _area_proxy(p[0]))
        best, source = best_pair
        details["selection_source"] = source
        return best, details

    # Fallback: largest contour's minEnclosingCircle as pseudo-ellipse
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        (cx, cy), r = cv2.minEnclosingCircle(c)
        ell = ((cx, cy), (2*r, 2*r), 0.0)
        details["method"] = "circle_fallback"
        details["selection_source"] = "fallback_circle"
        return ell, details

    return None, details

# ---------------- Crop and rectification ----------------

def ellipse_aabb(ellipse, margin_frac=0.02):
    (cx, cy), (w, h), angle_deg = ellipse
    a = max(w, h) / 2.0
    b = min(w, h) / 2.0
    theta = math.radians(angle_deg)
    rx = math.sqrt((a*math.cos(theta))**2 + (b*math.sin(theta))**2)
    ry = math.sqrt((a*math.sin(theta))**2 + (b*math.cos(theta))**2)
    m = float(margin_frac) * a
    x0 = int(round(cx - rx - m)); x1 = int(round(cx + rx + m))
    y0 = int(round(cy - ry - m)); y1 = int(round(cy + ry + m))
    return x0, y0, x1, y1

def crop_to_bbox(img, bbox):
    H, W = img.shape[:2]
    x0, y0, x1, y1 = bbox
    x0 = max(0, min(W, x0)); x1 = max(0, min(W, x1))
    y0 = max(0, min(H, y0)); y1 = max(0, min(H, y1))
    if x1 <= x0 or y1 <= y0:
        return img
    return img[y0:y1, x0:x1]

def affine_to_circle(ellipse, out_size=1024, margin=0.04):
    (cx, cy), (w, h), angle_deg = ellipse
    maj, minr = (w,h) if w>=h else (h,w)
    angle = np.deg2rad(angle_deg)
    # Translate to origin, rotate to align axes, scale to equalize radii, scale to output radius, center
    T = np.array([[1,0,-cx],[0,1,-cy],[0,0,1]], np.float32)
    R = np.array([[np.cos(-angle), -np.sin(-angle), 0],
                  [np.sin(-angle),  np.cos(-angle), 0],
                  [0,0,1]], np.float32)
    s = (maj/minr) if minr>0 else 1.0
    S = np.array([[1,0,0],[0,s,0],[0,0,1]], np.float32)
    R_target = (out_size/2.0)*(1.0 - float(margin))
    k = R_target / ((maj/2.0) + 1e-6)
    G = np.array([[k,0,0],[0,k,0],[0,0,1]], np.float32)
    C = np.array([[1,0,out_size/2.0],[0,1,out_size/2.0],[0,0,1]], np.float32)
    M = C @ G @ S @ R @ T
    return M[:2,:]

def sample_perimeter(ellipse, n=160):
    (cx, cy), (w, h), angle_deg = ellipse
    a, b = w/2.0, h/2.0
    theta = np.deg2rad(angle_deg)
    R = np.array([[np.cos(theta), -np.sin(theta)],
                  [np.sin(theta),  np.cos(theta)]], dtype=np.float32)
    ts = np.linspace(0, 2*np.pi, n, endpoint=False)
    pts = []
    for t in ts:
        ex, ey = a*np.cos(t), b*np.sin(t)
        p = (R @ np.array([ex, ey]).astype(np.float32).reshape(2,1)).ravel()
        pts.append([p[0]+cx, p[1]+cy])
    return np.array(pts, np.float32), ts

def circle_targets(ts, R, cx):
    return np.stack([cx[0]+R*np.cos(ts), cx[1]+R*np.sin(ts)], axis=1).astype(np.float32)

def homography_to_circle(ellipse, out_size=1024, margin=0.04):
    cx = np.array([out_size/2.0, out_size/2.0], dtype=np.float32)
    R_out = (out_size/2.0)*(1.0 - float(margin))
    src, ts = sample_perimeter(ellipse, n=160)
    dst = circle_targets(ts, R_out, cx)
    H, _ = cv2.findHomography(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=12000)
    return H

def rectified_from_ellipse(img, ellipse, out_size=1024, margin=0.04, method="affine"):
    if method == "homography":
        H = homography_to_circle(ellipse, out_size, margin)
        if H is not None and np.all(np.isfinite(H)) and abs(np.linalg.det(H)) > 1e-10:
            return cv2.warpPerspective(img, H, (out_size, out_size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), "homography"
        # fallback
    A = affine_to_circle(ellipse, out_size, margin)
    return cv2.warpAffine(img, A, (out_size, out_size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), "affine"

# ---------------- Debug overlay ----------------

def _elliptical_ring_mask(shape, ellipse, ring_count=10, band=3, min_scale=0.18):
    """Binary mask of ideal concentric ellipses derived from a base ellipse.
    Draws ring_count scaled ellipses with thickness=band and returns their union.
    """
    H, W = shape[:2]
    mask = np.zeros((H, W), np.uint8)
    (cx, cy), (w, h), ang = ellipse
    # scales from outer (1.0) to inner approximately equally spaced
    inner_scale = max(min_scale, 1.0/float(max(1, ring_count)))
    scales = np.linspace(1.0, inner_scale, ring_count)
    for s in scales:
        e = ((cx, cy), (w*s, h*s), ang)
        try:
            cv2.ellipse(mask, e, 255, band)
        except cv2.error:
            # If extremely small, skip
            continue
    return mask

def make_debug_overlay(img, edges, ellipse, line_mask=None, center=None,
                       elliptical_only=False, ring_count=10, ellipse_band=3):
    overlay = img.copy()
    # yellow edges (optionally only those on concentric ellipses)
    if elliptical_only and ellipse is not None:
        ell_mask = _elliptical_ring_mask(img.shape, ellipse, ring_count=ring_count, band=ellipse_band)
        edges_show = cv2.bitwise_and(edges, ell_mask)
    else:
        edges_show = edges
    edges_color = np.zeros_like(overlay)
    edges_color[edges_show > 0] = (0, 255, 255)
    overlay = cv2.addWeighted(overlay, 0.75, edges_color, 0.25, 0)
    # magenta lines mask (suppressed arrows)
    if line_mask is not None and np.any(line_mask > 0):
        lines_color = np.zeros_like(overlay)
        lines_color[line_mask > 0] = (255, 0, 255)
        overlay = cv2.addWeighted(overlay, 0.85, lines_color, 0.15, 0)
    # green ellipse
    if ellipse is not None:
        cv2.ellipse(overlay, ellipse, (0, 255, 0), 3)
        (cx, cy), _, _ = ellipse
        cv2.circle(overlay, (int(round(cx)), int(round(cy))), 6, (0,255,0), -1)
    # cyan center used for radial filtering
    if center is not None:
        cx, cy = center
        cv2.drawMarker(overlay, (int(round(cx)), int(round(cy))), (255,255,0), markerType=cv2.MARKER_CROSS, markerSize=14, thickness=2)
    return overlay

# ---------------- Reporting ----------------

def ellipse_perimeter_in_img_frac(ellipse, shape, n=240):
    H, W = shape[:2]
    src, _ = sample_perimeter(ellipse, n=n)
    xs = src[:,0]; ys = src[:,1]
    inside = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
    return float(np.count_nonzero(inside)) / float(len(src))

def ellipse_metrics(ellipse, edges, img_shape, center=None):
    (cx, cy), (w, h), ang = ellipse
    maj, minr = (w,h) if w>=h else (h,w)
    axis_ratio = float(minr) / (float(maj) + 1e-6)
    support = float(ellipse_support(ellipse, edges, n_samples=240, tol=1))
    in_img = ellipse_perimeter_in_img_frac(ellipse, img_shape, n=360)
    if center is None:
        center = (img_shape[1]/2.0, img_shape[0]/2.0)
    c_off = float(math.hypot(cx - center[0], cy - center[1]))
    return {
        "center": [float(cx), float(cy)],
        "axes": [float(w), float(h)],
        "angle_deg": float(ang),
        "major": float(maj),
        "minor": float(minr),
        "axis_ratio": float(axis_ratio),
        "support": float(support),
        "perimeter_in_img": float(in_img),
        "center_offset_px": c_off,
        "area_proxy": float(maj*minr),
    }

# ---------------- Batch processing + CLI ----------------

def process(input_glob, out_dir, size=1024, margin=0.04, debug=False,
            max_side=1600, use_clahe=False, suppress_lines=True,
            rectify="affine", use_color_guidance=True, radial_cos=0.35,
            save_report=False, elliptical_only=False, ring_count=10, ellipse_band=3,
            edge_contrast_scale=1.15, edge_grad_quantile=0.60, min_cc_area=24,
            min_major_frac=0.12, enhance=False, enh_contrast=None, enh_brightness=None,
            enh_saturation=None, enh_value=None):
    os.makedirs(out_dir, exist_ok=True)
    # Expand brace patterns
    paths = []
    for pat in expand_brace_pattern(input_glob):
        paths.extend(glob.glob(pat))
    paths = sorted(set(paths))
    if not paths:
        print(f"No files matched: {input_glob}")
        return
    for p in paths:
        try:
            img0 = cv2.imread(p)
            if img0 is None:
                print(f"Read fail: {p}"); continue
            img = resize_longest_side(img0, max_side=max_side)
            if enhance:
                # defaults if not provided via CLI
                c = 1.12 if enh_contrast is None else enh_contrast
                b = 12.0 if enh_brightness is None else enh_brightness
                s = 1.15 if enh_saturation is None else enh_saturation
                v = 1.05 if enh_value is None else enh_value
                img = enhance_bcs(img, contrast=c, brightness=b, saturation=s, value=v)
            ell, details = find_largest_ellipse(
                img, use_clahe=use_clahe, suppress_lines=suppress_lines,
                min_area_frac=0.0075, min_points=50, min_axis_ratio=0.35,
                require_support=True, support_thresh=0.55, relax_pass=True, use_ransac=True,
                use_color_guidance=use_color_guidance, radial_cos_thresh=radial_cos,
                edge_contrast_scale=edge_contrast_scale, edge_grad_quantile=edge_grad_quantile,
                min_cc_area=min_cc_area, min_major_frac=min_major_frac)
            if ell is None:
                print(f"FAIL: {p}: no ellipse or circle detected")
                continue

            rectified, warp_m = rectified_from_ellipse(img, ell, out_size=size, margin=margin, method=rectify)
            crop = crop_to_bbox(img, ellipse_aabb(ell, margin_frac=0.02))
            dbg = make_debug_overlay(
                img,
                details.get("edges", np.zeros(img.shape[:2], np.uint8)),
                ell,
                line_mask=details.get("line_mask"),
                center=details.get("center"),
                elliptical_only=elliptical_only,
                ring_count=ring_count,
                ellipse_band=ellipse_band
            ) if debug else None

            base = os.path.splitext(os.path.basename(p))[0]
            out_base = os.path.join(out_dir, base)
            cv2.imwrite(f"{out_base}_rectified_{size}.png", rectified)
            cv2.imwrite(f"{out_base}_crop.png", crop)
            if debug and dbg is not None:
                cv2.imwrite(f"{out_base}_debug.png", dbg)
            # Build fit report
            metrics = ellipse_metrics(ell, details.get("edges", np.zeros(img.shape[:2], np.uint8)), img.shape, details.get("center"))
            report = {
                "file": p,
                "output_rectified": f"{out_base}_rectified_{size}.png",
                "selection_method": details.get("method"),
                "selection_source": details.get("selection_source"),
                "rectify": warp_m,
                "used_color_guidance": bool(use_color_guidance),
                "radial_cos_thresh": float(radial_cos),
                "suppressed_lines": bool(suppress_lines),
                "edges_px": int(np.count_nonzero(details.get("edges", 0))),
                "line_mask_px": int(np.count_nonzero(details.get("line_mask", 0))) if details.get("line_mask") is not None else 0,
                "metrics": metrics,
            }
            if save_report:
                with open(f"{out_base}_report.json", "w", encoding="utf-8") as f:
                    json.dump(report, f, indent=2)
            # Concise console summary
            print(
                f"OK: {p} -> {out_base}_rectified_{size}.png "
                f"src={report['selection_source']} rect={warp_m} "
                f"axis={metrics['axis_ratio']:.3f} sup={metrics['support']:.2f} "
                f"inImg={metrics['perimeter_in_img']:.2f} cOff={metrics['center_offset_px']:.1f}px"
            )
        except Exception as e:
            print(f"FAIL: {p}: {e}")

def main():
    ap = argparse.ArgumentParser(description="Detect largest ellipse and optionally rectify to a circle.")
    ap.add_argument("--input", required=True, help="Input glob, e.g. 'photos/*.jpg' or 'photos/*.{jpg,jpeg}'")
    ap.add_argument("--out_dir", required=True, help="Output folder")
    ap.add_argument("--size", type=int, default=1024, help="Output side length (px) for rectified image")
    ap.add_argument("--margin", type=float, default=0.04, help="Margin fraction for rectified circle (0..0.2)")
    ap.add_argument("--max_side", type=int, default=1600, help="Resize longest image side to this many pixels")
    ap.add_argument("--clahe", action="store_true", help="Enable CLAHE contrast boost before edge detection")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--ignore_arrows", dest="suppress_lines", action="store_true", help="Ignore long straight lines (arrow shafts) in ellipse analysis [default]")
    grp.add_argument("--keep_arrows", dest="suppress_lines", action="store_false", help="Do not suppress long straight lines")
    ap.set_defaults(suppress_lines=True)
    ap.add_argument("--rectify", choices=["affine","homography"], default="affine", help="Rectification method")
    ap.add_argument("--no_color_guidance", dest="use_color_guidance", action="store_false", help="Disable color-based ROI guidance")
    ap.add_argument("--radial_cos", type=float, default=0.35, help="Cosine threshold for radial edge filter (0..1)")
    ap.add_argument("--edge_contrast_scale", type=float, default=1.15, help="Scale Canny thresholds (>1 = require higher contrast)")
    ap.add_argument("--edge_grad_quantile", type=float, default=0.60, help="Quantile of gradient magnitude to keep edges (0..0.99)")
    ap.add_argument("--min_cc_area", type=int, default=24, help="Minimum connected-component area in edge map")
    ap.add_argument("--debug", action="store_true", help="Save debug overlays of edges + chosen ellipse")
    ap.add_argument("--save_report", action="store_true", help="Save per-image report as JSON next to outputs")
    ap.add_argument("--elliptical_only", action="store_true", help="Debug overlay shows only edges near concentric ellipses")
    ap.add_argument("--ring_count", type=int, default=10, help="Number of concentric ellipses to show in debug overlay")
    ap.add_argument("--ellipse_band", type=int, default=3, help="Thickness of overlay ellipse bands in pixels")
    # Enhancement controls
    ap.add_argument("--enhance", action="store_true", help="Apply brightness/contrast/saturation boost before detection")
    ap.add_argument("--enh_contrast", type=float, default=None, help="Contrast multiplier for enhancement (default 1.12 if --enhance)")
    ap.add_argument("--enh_brightness", type=float, default=None, help="Brightness offset (0..255) for enhancement (default 12 if --enhance)")
    ap.add_argument("--enh_saturation", type=float, default=None, help="Saturation multiplier in HSV (default 1.15 if --enhance)")
    ap.add_argument("--enh_value", type=float, default=None, help="Value (brightness) multiplier in HSV (default 1.05 if --enhance)")
    args = ap.parse_args()

    process(args.input, args.out_dir, size=args.size, margin=args.margin, debug=args.debug,
            max_side=args.max_side, use_clahe=args.clahe, suppress_lines=args.suppress_lines,
            rectify=args.rectify, use_color_guidance=args.use_color_guidance, radial_cos=args.radial_cos,
            save_report=args.save_report, elliptical_only=args.elliptical_only,
            ring_count=args.ring_count, ellipse_band=args.ellipse_band,
            edge_contrast_scale=args.edge_contrast_scale, edge_grad_quantile=args.edge_grad_quantile,
            min_cc_area=args.min_cc_area, enhance=args.enhance, enh_contrast=args.enh_contrast,
            enh_brightness=args.enh_brightness, enh_saturation=args.enh_saturation,
            enh_value=args.enh_value)

if __name__ == "__main__":
    main()
