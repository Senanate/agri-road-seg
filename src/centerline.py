"""Road mask post-processing and navigation centerline extraction (Proposal Sec. 3.2, Eqs. 3-5).

Provides two extractors on the same binary mask for Sec. 3.8 ablation:
  1. extract_centerline_raw:         direct row-wise left/right boundary midpoints without constraints
  2. extract_centerline_constrained: near-field connected component + morph smoothing +
                                     optional homography H ground projection + width/residual/inter-frame
                                     constrained weighted quadratic fit
"""
from typing import Dict, Optional, Tuple

import cv2
import numpy as np


def select_nearfield_component(mask: np.ndarray, near_ratio: float = 0.75) -> np.ndarray:
    """Keep the largest connected road component touching the near-field bottom band and smooth borders."""
    bin_m = (mask > 0).astype(np.uint8)
    if bin_m.sum() == 0:
        return bin_m

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bin_m = cv2.morphologyEx(bin_m, cv2.MORPH_CLOSE, k)
    bin_m = cv2.morphologyEx(bin_m, cv2.MORPH_OPEN, k)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_m, connectivity=8)
    if num_labels <= 1:
        return bin_m

    h = bin_m.shape[0]
    near_y = int(h * near_ratio)
    best_id, best_area = 0, 0
    for cid in range(1, num_labels):
        # Must touch the near-field band directly ahead of the vehicle
        if (labels[near_y:, :] == cid).any():
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area > best_area:
                best_area = area
                best_id = cid

    if best_id == 0:
        # Fallback to globally largest component if near-field is occluded
        areas = stats[1:, cv2.CC_STAT_AREA]
        best_id = int(np.argmax(areas)) + 1

    return (labels == best_id).astype(np.uint8)


def _sample_row_midpoints(bin_m: np.ndarray, num_rows: int = 24, min_width_px: int = 8):
    """Sample left/right boundary points and widths along horizontal scanlines from bottom upward."""
    h, w = bin_m.shape
    ys_all = np.where(bin_m.any(axis=1))[0]
    if len(ys_all) < 4:
        return np.empty((0, 3), dtype=np.float32)  # columns: [u_center, v_row, width_px]

    y_top, y_bot = int(ys_all[0]), int(ys_all[-1])
    scan_ys = np.linspace(y_bot, y_top, num_rows).astype(int)
    scan_ys = np.unique(scan_ys)[::-1]  # bottom (near) -> top (far)

    pts = []
    for y in scan_ys:
        xs = np.where(bin_m[y] > 0)[0]
        if len(xs) < 2:
            continue
        x_l, x_r = float(xs[0]), float(xs[-1])
        width = x_r - x_l
        if width < min_width_px:
            continue
        pts.append((0.5 * (x_l + x_r), float(y), width))
    return np.array(pts, dtype=np.float32) if pts else np.empty((0, 3), dtype=np.float32)


def extract_centerline_raw(mask: np.ndarray, num_rows: int = 24) -> Dict:
    """Baseline: direct boundary midpoint extraction without connected-component or geometric constraints."""
    bin_m = (mask > 0).astype(np.uint8)
    pts = _sample_row_midpoints(bin_m, num_rows=num_rows, min_width_px=2)
    h, _ = bin_m.shape
    if len(pts) < 3:
        return {"valid": False, "points_uv": np.empty((0, 2)), "lookahead_ratio": 0.0}
    lookahead = float((pts[:, 1].max() - pts[:, 1].min()) / max(h, 1))
    return {
        "valid": True,
        "points_uv": pts[:, :2],
        "lookahead_ratio": lookahead,
    }


def _project_points_homography(uv: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Proposal Eq. 3: s [X, Y, 1]^T = H [u, v, 1]^T."""
    ones = np.ones((len(uv), 1), dtype=np.float64)
    hom = np.hstack([uv.astype(np.float64), ones])
    proj = (H @ hom.T).T
    xy = proj[:, :2] / np.maximum(np.abs(proj[:, 2:3]), 1e-8)
    return xy


def extract_centerline_constrained(
    mask: np.ndarray,
    H: Optional[np.ndarray] = None,
    prev_coeffs: Optional[np.ndarray] = None,
    num_rows: int = 24,
    max_residual_ratio: float = 0.06,
    max_frame_shift_ratio: float = 0.15,
) -> Dict:
    """Proposed pipeline (Proposal Sec. 3.2, Eqs. 3-5):
    near-field CC -> row sampling -> perspective width filter -> distance-weighted quadratic fit
    -> residual & inter-frame jump gating.
    """
    h, w = mask.shape[:2]
    clean_m = select_nearfield_component(mask)
    pts = _sample_row_midpoints(clean_m, num_rows=num_rows, min_width_px=max(8, int(w * 0.03)))
    if len(pts) < 4:
        return {"valid": False, "points_uv": np.empty((0, 2)), "coeffs": prev_coeffs, "clean_mask": clean_m, "lookahead_ratio": 0.0}

    # Perspective width monotonicity / outlier filter: road width should not suddenly explode farther up
    u_c, v_r, widths = pts[:, 0], pts[:, 1], pts[:, 2]
    med_w = float(np.median(widths))
    keep = (widths >= 0.20 * med_w) & (widths <= 2.20 * med_w)
    if keep.sum() >= 4:
        u_c, v_r, widths = u_c[keep], v_r[keep], widths[keep]

    # Forward coordinate x_fwd increases from near (bottom) to far (top); lateral coordinate y_lat is center offset
    if H is not None:
        xy = _project_points_homography(np.stack([u_c, v_r], axis=1), H)
        x_fwd, y_lat = xy[:, 0], xy[:, 1]
    else:
        x_fwd = (h - 1.0 - v_r) / float(h)   # normalized forward distance [0, 1]
        y_lat = u_c                          # image column u in pixels

    # Distance-decay weights: trust near-field points more strongly (Defense Q4)
    x_norm = (x_fwd - x_fwd.min()) / max(float(x_fwd.max() - x_fwd.min()), 1e-6)
    weights = np.exp(-1.5 * x_norm) * np.clip(widths / max(med_w, 1.0), 0.3, 1.2)
    sqrt_w = np.sqrt(np.maximum(weights, 1e-4))

    # Weighted quadratic least squares (Proposal Eqs. 4-5): y = a0 + a1*x + a2*x^2
    # np.polyfit returns [a2, a1, a0]
    p_hi = np.polyfit(x_fwd, y_lat, deg=2, w=sqrt_w)
    coeffs = np.array([p_hi[2], p_hi[1], p_hi[0]], dtype=np.float64)
    y_pred = coeffs[0] + coeffs[1] * x_fwd + coeffs[2] * (x_fwd ** 2)
    residual = float(np.sqrt(np.mean((y_lat - y_pred) ** 2)))

    # Residual outlier check (re-fit dropping top 25% outlier rows if residual is large)
    res_thresh = (max_residual_ratio * w) if H is None else 0.35
    if residual > res_thresh and len(x_fwd) >= 6:
        errs = np.abs(y_lat - y_pred)
        inliers = errs <= np.percentile(errs, 75)
        if inliers.sum() >= 4:
            p_hi = np.polyfit(x_fwd[inliers], y_lat[inliers], deg=2, w=sqrt_w[inliers])
            coeffs = np.array([p_hi[2], p_hi[1], p_hi[0]], dtype=np.float64)
            y_pred = coeffs[0] + coeffs[1] * x_fwd + coeffs[2] * (x_fwd ** 2)
            residual = float(np.sqrt(np.mean((y_lat[inliers] - y_pred[inliers]) ** 2)))

    # Optional inter-frame jump gating (used in online video / sequential inference)
    gated = False
    if prev_coeffs is not None:
        shift_thresh = (max_frame_shift_ratio * w) if H is None else 0.40
        if abs(coeffs[0] - prev_coeffs[0]) > shift_thresh:
            coeffs = 0.7 * prev_coeffs + 0.3 * coeffs
            gated = True

    if H is None:
        v_eval = np.linspace(v_r.max(), v_r.min(), 30)
        x_eval = (h - 1.0 - v_eval) / float(h)
        u_eval = np.clip(coeffs[0] + coeffs[1] * x_eval + coeffs[2] * (x_eval ** 2), 0, w - 1)
        pts_uv = np.stack([u_eval, v_eval], axis=1)
    else:
        pts_uv = np.stack([u_c, v_r], axis=1)

    lookahead = float((v_r.max() - v_r.min()) / max(h, 1))
    return {
        "valid": True,
        "points_uv": pts_uv,
        "coeffs": coeffs,
        "residual": residual,
        "gated": gated,
        "clean_mask": clean_m,
        "lookahead_ratio": lookahead,
    }


def eval_centerline_lateral_error(pred_res: Dict, gt_mask: np.ndarray) -> Optional[Tuple[float, float]]:
    """Compute lateral error (px MAE, px RMSE) between predicted centerline and GT road center on shared rows."""
    if not pred_res.get("valid", False) or len(pred_res["points_uv"]) < 3:
        return None
    gt_clean = select_nearfield_component(gt_mask)
    gt_pts = _sample_row_midpoints(gt_clean, num_rows=24, min_width_px=8)
    if len(gt_pts) < 3:
        return None

    # Interpolate predicted u(v) onto GT scanline rows that overlap vertically
    p_uv = pred_res["points_uv"]
    order = np.argsort(p_uv[:, 1])
    p_v, p_u = p_uv[order, 1], p_uv[order, 0]

    v_min, v_max = p_v[0], p_v[-1]
    shared = (gt_pts[:, 1] >= v_min) & (gt_pts[:, 1] <= v_max)
    if shared.sum() < 2:
        return None

    u_pred_interp = np.interp(gt_pts[shared, 1], p_v, p_u)
    diff = u_pred_interp - gt_pts[shared, 0]
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    return mae, rmse
