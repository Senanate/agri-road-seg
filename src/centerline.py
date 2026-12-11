"""道路掩码后处理与行间导航中心线提取模块（对应开题报告第 3.2 节式 3-5 与 3.8 节消融对比）。

在同一分割掩码上提供两套提取器以便定量对比几何约束的作用：
  1. extract_centerline_raw:         基线方法，直接逐行取左右边界中点，不做连通域与几何过滤
  2. extract_centerline_constrained: 本课题方法，依次执行形态学去噪 -> 近场最大连通域筛选 ->
                                     可选单应矩阵 H 地面投影 -> 宽度异常剔除 -> 距离加权二次拟合
                                     -> 残差重拟合与帧间跳变门限抑制
"""
from typing import Dict, Optional, Tuple

import cv2
import numpy as np


def select_nearfield_component(mask: np.ndarray, near_ratio: float = 0.75) -> np.ndarray:
    """形态学平滑边界并保留与车头前方近场区域（图像底部）相连的最大道路连通域。"""
    bin_m = (mask > 0).astype(np.uint8)
    if bin_m.sum() == 0:
        return bin_m

    # 先闭运算填补路面内部小孔洞，再开运算滤除路外孤立碎噪点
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
        # 只接收与图像底部近场带相交的连通域，直接屏蔽远处树隙/天空误分块
        if (labels[near_y:, :] == cid).any():
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area > best_area:
                best_area = area
                best_id = cid

    if best_id == 0:
        # 若近场被临时遮挡，退化为保留全局最大连通域防止输出全空
        areas = stats[1:, cv2.CC_STAT_AREA]
        best_id = int(np.argmax(areas)) + 1

    return (labels == best_id).astype(np.uint8)


def _sample_row_midpoints(bin_m: np.ndarray, num_rows: int = 24, min_width_px: int = 8):
    """沿水平扫描线自下而上（由近及远）采样道路左右边界中点及对应行宽。"""
    h, w = bin_m.shape
    ys_all = np.where(bin_m.any(axis=1))[0]
    if len(ys_all) < 4:
        return np.empty((0, 3), dtype=np.float32)  # 三列依次为 [中心列 u, 行号 v, 像素宽 width]

    y_top, y_bot = int(ys_all[0]), int(ys_all[-1])
    scan_ys = np.linspace(y_bot, y_top, num_rows).astype(int)
    scan_ys = np.unique(scan_ys)[::-1]  # 按由近（底部大 v）到远（顶部小 v）排序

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
    """基线提取器：直接对原始二值掩码逐行取中点，不做连通域过滤与曲线拟合。"""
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
    """单应矩阵地面投影（对应开题报告式 3）：s [X, Y, 1]^T = H [u, v, 1]^T。"""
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
    """几何约束加权二次中心线提取（对应开题报告式 3-5）。

    当实车标定好 3x3 地面单应矩阵 H 后传入即可在车体米制坐标系拟合；
    在无标定参数的公开数据集或视频测试时 H=None，在归一化图像前视坐标系下执行相同拟合逻辑。
    """
    h, w = mask.shape[:2]
    clean_m = select_nearfield_component(mask)
    pts = _sample_row_midpoints(clean_m, num_rows=num_rows, min_width_px=max(8, int(w * 0.03)))
    if len(pts) < 4:
        return {"valid": False, "points_uv": np.empty((0, 2)), "coeffs": prev_coeffs, "clean_mask": clean_m, "lookahead_ratio": 0.0}

    # 1. 道路宽度异常过滤：剔除因单侧误分割导致的宽度骤增/骤减异常行
    u_c, v_r, widths = pts[:, 0], pts[:, 1], pts[:, 2]
    med_w = float(np.median(widths))
    keep = (widths >= 0.20 * med_w) & (widths <= 2.20 * med_w)
    if keep.sum() >= 4:
        u_c, v_r, widths = u_c[keep], v_r[keep], widths[keep]

    # 2. 构建前视坐标 x_fwd（由近到远递增）与横向坐标 y_lat
    if H is not None:
        xy = _project_points_homography(np.stack([u_c, v_r], axis=1), H)
        x_fwd, y_lat = xy[:, 0], xy[:, 1]
    else:
        x_fwd = (h - 1.0 - v_r) / float(h)   # 归一化图像前视距离 [0, 1]
        y_lat = u_c                          # 图像列坐标 u（像素）

    # 3. 距离衰减 + 宽度置信度赋权：更信任近场可靠边界，降低远端透视拉伸误差影响
    x_norm = (x_fwd - x_fwd.min()) / max(float(x_fwd.max() - x_fwd.min()), 1e-6)
    weights = np.exp(-1.5 * x_norm) * np.clip(widths / max(med_w, 1.0), 0.3, 1.2)
    sqrt_w = np.sqrt(np.maximum(weights, 1e-4))

    # 4. 加权二次最小二乘拟合（对应报告式 4-5）：y = a0 + a1*x + a2*x^2
    # 注意 np.polyfit 返回按降幂排列的 [a2, a1, a0]，需反转为 [a0, a1, a2]
    p_hi = np.polyfit(x_fwd, y_lat, deg=2, w=sqrt_w)
    coeffs = np.array([p_hi[2], p_hi[1], p_hi[0]], dtype=np.float64)
    y_pred = coeffs[0] + coeffs[1] * x_fwd + coeffs[2] * (x_fwd ** 2)
    residual = float(np.sqrt(np.mean((y_lat - y_pred) ** 2)))

    # 5. 残差离群行剔除重拟合：若整体拟合残差超限，丢弃误差最大的前 25% 采样行重拟合
    res_thresh = (max_residual_ratio * w) if H is None else 0.35
    if residual > res_thresh and len(x_fwd) >= 6:
        errs = np.abs(y_lat - y_pred)
        inliers = errs <= np.percentile(errs, 75)
        if inliers.sum() >= 4:
            p_hi = np.polyfit(x_fwd[inliers], y_lat[inliers], deg=2, w=sqrt_w[inliers])
            coeffs = np.array([p_hi[2], p_hi[1], p_hi[0]], dtype=np.float64)
            y_pred = coeffs[0] + coeffs[1] * x_fwd + coeffs[2] * (x_fwd ** 2)
            residual = float(np.sqrt(np.mean((y_lat[inliers] - y_pred[inliers]) ** 2)))

    # 6. 在线视频/实车帧间跳变抑制：相邻帧近端截距突变超限时做指数平滑阻尼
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
    """计算预测中心线与真值道路中心在公共扫描行上的横向偏差（像素 MAE 与 RMSE）。"""
    if not pred_res.get("valid", False) or len(pred_res["points_uv"]) < 3:
        return None
    gt_clean = select_nearfield_component(gt_mask)
    gt_pts = _sample_row_midpoints(gt_clean, num_rows=24, min_width_px=8)
    if len(gt_pts) < 3:
        return None

    # 将预测中心线按行号 v 插值对齐到真值采样行上再做横向差值统计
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
