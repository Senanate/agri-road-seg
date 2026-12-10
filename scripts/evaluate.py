"""Evaluate trained U-Net on test set: per-source pixel metrics, centerline ablation, latency, and visual grid."""
import argparse
import json
import os
import random
import time
from collections import defaultdict

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.centerline import (
    eval_centerline_lateral_error,
    extract_centerline_constrained,
    extract_centerline_raw,
)
from src.dataset import IMAGENET_MEAN, IMAGENET_STD, RoadSegDataset
from src.models import build_model


def draw_polyline(img: np.ndarray, pts_uv: np.ndarray, color, thickness: int = 2):
    if len(pts_uv) < 2:
        return
    arr = np.round(pts_uv).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [arr], isClosed=False, color=color, thickness=thickness, lineType=cv2.LINE_AA)


def denorm_bgr(img_t: torch.Tensor) -> np.ndarray:
    rgb = img_t.cpu().numpy().transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN
    rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


@torch.no_grad()
def benchmark_latency(model, img_size, device, use_amp: bool = True, runs: int = 200):
    w, h = img_size
    dummy = torch.randn(1, 3, h, w, device=device)
    for _ in range(20):
        with torch.amp.autocast("cuda", enabled=use_amp):
            _ = torch.sigmoid(model(dummy))
    if device.type == "cuda":
        torch.cuda.synchronize()

    times_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", enabled=use_amp):
            _ = torch.sigmoid(model(dummy))
        if device.type == "cuda":
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times_ms)
    return {
        "mean_ms": round(float(arr.mean()), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "fps": round(1000.0 / max(float(arr.mean()), 1e-6), 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--ckpt", required=True, help="Path to best.pt")
    ap.add_argument("--out-dir", default="", help="Output folder (defaults to ckpt directory)")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--tau", type=float, default=-1.0, help="Override threshold (<0 uses best_tau from ckpt)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-samples", type=int, default=0)
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.ckpt))
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    arch = ck["arch"]
    img_size = tuple(ck["img_size"])  # (W, H)
    tau = args.tau if args.tau > 0 else float(ck.get("best_tau", 0.5))

    model = build_model(arch).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    ds = RoadSegDataset(args.data_dir, args.split, img_size=img_size, sources="all", augment=False, max_samples=args.max_samples or None)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=use_amp)

    pix = defaultdict(lambda: [0.0, 0.0, 0.0])  # [tp, fp, fn]
    cl_stats = defaultdict(lambda: {"total": 0, "raw_valid": 0, "con_valid": 0, "raw_mae": [], "raw_rmse": [], "con_mae": [], "con_rmse": [], "con_lookahead": []})
    post_ms = []
    vis_pool = defaultdict(list)

    with torch.no_grad():
        for imgs, masks, sources, rels in loader:
            imgs_d = imgs.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                probs = torch.sigmoid(model(imgs_d))
            preds = (probs >= tau).cpu().numpy()[:, 0].astype(np.uint8)
            gts = masks.numpy()[:, 0].astype(np.uint8)

            for i, src in enumerate(sources):
                p, g = preds[i], gts[i]
                tp = float((p & g).sum())
                fp = float((p & (1 - g)).sum())
                fn = float(((1 - p) & g).sum())
                for key in ("all", src):
                    pix[key][0] += tp
                    pix[key][1] += fp
                    pix[key][2] += fn

                raw_res = extract_centerline_raw(p)
                t0 = time.perf_counter()
                con_res = extract_centerline_constrained(p)
                post_ms.append((time.perf_counter() - t0) * 1000.0)

                raw_err = eval_centerline_lateral_error(raw_res, g)
                con_err = eval_centerline_lateral_error(con_res, g)

                for key in ("all", src):
                    st = cl_stats[key]
                    st["total"] += 1
                    if raw_res["valid"]:
                        st["raw_valid"] += 1
                    if con_res["valid"]:
                        st["con_valid"] += 1
                        st["con_lookahead"].append(con_res["lookahead_ratio"])
                    if raw_err is not None:
                        st["raw_mae"].append(raw_err[0])
                        st["raw_rmse"].append(raw_err[1])
                    if con_err is not None:
                        st["con_mae"].append(con_err[0])
                        st["con_rmse"].append(con_err[1])

                if len(vis_pool[src]) < 24:
                    vis_pool[src].append((denorm_bgr(imgs[i]), g, p, raw_res, con_res, os.path.basename(rels[i])))

    # Aggregate results
    w_px = float(img_size[0])
    pixel_report = {}
    for key, (tp, fp, fn) in sorted(pix.items()):
        iou = tp / max(tp + fp + fn, 1e-6)
        dice = (2.0 * tp) / max(2.0 * tp + fp + fn, 1e-6)
        prec = tp / max(tp + fp, 1e-6)
        rec = tp / max(tp + fn, 1e-6)
        pixel_report[key] = {
            "iou": round(iou, 5),
            "dice": round(dice, 5),
            "precision": round(prec, 5),
            "recall": round(rec, 5),
        }

    centerline_report = {}
    for key, st in sorted(cl_stats.items()):
        n = max(st["total"], 1)
        centerline_report[key] = {
            "frames": st["total"],
            "raw_valid_rate": round(st["raw_valid"] / n, 4),
            "constrained_valid_rate": round(st["con_valid"] / n, 4),
            "raw_lat_mae_px": round(float(np.mean(st["raw_mae"])), 2) if st["raw_mae"] else None,
            "raw_lat_rmse_px": round(float(np.mean(st["raw_rmse"])), 2) if st["raw_rmse"] else None,
            "constrained_lat_mae_px": round(float(np.mean(st["con_mae"])), 2) if st["con_mae"] else None,
            "constrained_lat_rmse_px": round(float(np.mean(st["con_rmse"])), 2) if st["con_rmse"] else None,
            "constrained_lat_rmse_pct_width": round(100.0 * float(np.mean(st["con_rmse"])) / w_px, 2) if st["con_rmse"] else None,
            "mean_lookahead_ratio": round(float(np.mean(st["con_lookahead"])), 3) if st["con_lookahead"] else 0.0,
        }

    lat = benchmark_latency(model, img_size, device, use_amp=use_amp)
    lat["cpu_centerline_mean_ms"] = round(float(np.mean(post_ms)), 3) if post_ms else 0.0

    report = {
        "ckpt": os.path.basename(args.ckpt),
        "split": args.split,
        "arch": arch,
        "img_size": list(img_size),
        "tau": tau,
        "pixel_metrics": pixel_report,
        "centerline_ablation": centerline_report,
        "latency": lat,
    }
    res_path = os.path.join(out_dir, f"eval_{args.split}.json")
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # Render thesis-ready visual grid (up to 4 samples per source: RGB | GT | Pred | Raw(Yellow) vs Constrained(Green))
    random.seed(42)
    rows_vis = []
    for src, cands in sorted(vis_pool.items()):
        picks = random.sample(cands, min(4, len(cands)))
        for bgr, g, p, raw_res, con_res, fname in picks:
            gt_vis = bgr.copy()
            gt_vis[g == 1] = (gt_vis[g == 1] * 0.55 + np.array([0, 220, 0]) * 0.45).astype(np.uint8)
            pr_vis = bgr.copy()
            pr_vis[p == 1] = (pr_vis[p == 1] * 0.55 + np.array([255, 160, 0]) * 0.45).astype(np.uint8)
            cl_vis = bgr.copy()
            clean_m = con_res.get("clean_mask", p)
            cl_vis[clean_m == 1] = (cl_vis[clean_m == 1] * 0.65 + np.array([0, 180, 0]) * 0.35).astype(np.uint8)
            if raw_res["valid"]:
                draw_polyline(cl_vis, raw_res["points_uv"], (0, 255, 255), thickness=2)      # Yellow = Raw
            if con_res["valid"]:
                draw_polyline(cl_vis, con_res["points_uv"], (0, 255, 0), thickness=2)        # Green  = Constrained

            cv2.putText(bgr, f"{src}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            cv2.putText(gt_vis, "GT", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            cv2.putText(pr_vis, f"Pred(tau={tau})", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            cv2.putText(cl_vis, "Y:Raw / G:Fit", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            rows_vis.append(np.hstack([bgr, gt_vis, pr_vis, cl_vis]))

    if rows_vis:
        vis_path = os.path.join(out_dir, f"vis_{args.split}_grid.jpg")
        ok, buf = cv2.imencode(".jpg", np.vstack(rows_vis), [cv2.IMWRITE_JPEG_QUALITY, 92])
        assert ok
        with open(vis_path, "wb") as f:
            f.write(buf.tobytes())
        print(f"Saved visual comparison grid: {vis_path}", flush=True)

    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
