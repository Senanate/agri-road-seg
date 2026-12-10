"""Clean, unify binary road masks, resize to 512x288 (16:9), and package ORFD + Agroscapes (GH*) into one zip.

Outputs:
  - data/processed/orfd_agroscapes_512x288.zip
  - docs/assets/dataset_preview.jpg  (visual sanity check across splits & sources)
"""
import concurrent.futures
import csv
import glob
import io
import json
import os
import random
import sys
import time
import zipfile
from collections import Counter, defaultdict

import cv2
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ORFD_ROOT = str(REPO_ROOT.parent / "datasets" / "ORFD")
AGRO_ROOT = str(REPO_ROOT.parent / "datasets" / "Agroscapes")
OUT_ZIP = str(REPO_ROOT / "data" / "processed" / "orfd_agroscapes_512x288.zip")
PREVIEW_IMG = str(REPO_ROOT / "docs" / "assets" / "dataset_preview.jpg")

TARGET_W, TARGET_H = 512, 288
JPEG_QUALITY = 95
WORKERS = 8


def collect_items():
    """Collect (split, source, sequence, out_stem, img_path, mask_path, rule) with strict sequence isolation."""
    items = []
    skipped = Counter()

    # 1. ORFD: keep official sequence-isolated splits
    orfd_map = [("training", "train"), ("validation", "val"), ("testing", "test")]
    for src_sp, dst_sp in orfd_map:
        imgs = sorted(glob.glob(os.path.join(ORFD_ROOT, src_sp, "image_data", "*.png")))
        for ip in imgs:
            base = os.path.basename(ip)
            if base.startswith("._"):
                skipped["orfd_junk"] += 1
                continue
            stem = os.path.splitext(base)[0]
            mp = os.path.join(ORFD_ROOT, src_sp, "gt_image", f"{stem}_fillcolor.png")
            if not os.path.exists(mp):
                skipped["orfd_missing_mask"] += 1
                continue
            items.append((dst_sp, "orfd", f"orfd_{src_sp}", f"orfd_{stem}", ip, mp, "orfd"))

    # 2. Agroscapes: keep ground-view GH* only; isolate GH010005 (train) vs GH010041 (val/test)
    agro_specs = [
        ("manual", "GH010005", "train", "agroscapes_manual"),
        ("auto-labels", "GH010005", "train", "agroscapes_auto"),
        ("auto-labels", "GH010041", "val", "agroscapes_auto"),
        ("manual", "GH010041", "test", "agroscapes_manual"),
    ]
    for sub in ("manual", "auto-labels"):
        dji_cnt = len([p for p in glob.glob(os.path.join(AGRO_ROOT, sub, "images", "DJI*")) if not os.path.basename(p).startswith("._")])
        skipped["agro_dji_excluded"] += dji_cnt

    for sub, seq, dst_sp, source in agro_specs:
        imgs = sorted(glob.glob(os.path.join(AGRO_ROOT, sub, "images", f"{seq}*")))
        for ip in imgs:
            base = os.path.basename(ip)
            if base.startswith("._"):
                skipped["agro_junk"] += 1
                continue
            stem = os.path.splitext(base)[0]
            mp = os.path.join(AGRO_ROOT, sub, "labels", f"{stem}.png")
            if not os.path.exists(mp):
                skipped["agro_missing_mask"] += 1
                continue
            tag = "m" if sub == "manual" else "a"
            items.append((dst_sp, source, seq, f"agro_{tag}_{stem}", ip, mp, "agro"))

    return items, skipped


def process_one(item):
    """Read, validate, binarize mask, resize 512x288, encode RGB JPEG + binary mask PNG."""
    split, source, seq, out_stem, ip, mp, rule = item
    im = cv2.imread(ip, cv2.IMREAD_COLOR)
    if im is None or im.size == 0:
        return ("corrupt_image", item)

    gt = cv2.imread(mp, cv2.IMREAD_UNCHANGED)
    if gt is None or gt.size == 0:
        return ("corrupt_mask", item)

    if im.shape[:2] != gt.shape[:2]:
        return ("shape_mismatch", item)

    # Unify binary road mask: 255 = navigable road, 0 = background
    if rule == "orfd":
        # Official ORFD_dataset.py: rgb_gt[:,:,2] > 200 <=> bgr_gt[:,:,0] > 200
        chan = gt[:, :, 0] if gt.ndim == 3 else gt
        bin_mask = np.where(chan > 200, 255, 0).astype(np.uint8)
    else:
        # Agroscapes: class 0 = soil (navigable ground), classes 1..8 = crops/sky/obstacles
        chan = gt[:, :, 0] if gt.ndim == 3 else gt
        bin_mask = np.where(chan == 0, 255, 0).astype(np.uint8)

    im_rs = cv2.resize(im, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)
    mk_rs = cv2.resize(bin_mask, (TARGET_W, TARGET_H), interpolation=cv2.INTER_NEAREST)

    road_ratio = float((mk_rs == 255).mean())

    ok1, img_buf = cv2.imencode(".jpg", im_rs, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    ok2, mk_buf = cv2.imencode(".png", mk_rs, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    if not (ok1 and ok2):
        return ("encode_error", item)

    return (
        "ok",
        {
            "split": split,
            "source": source,
            "sequence": seq,
            "img_rel": f"{split}/images/{out_stem}.jpg",
            "mask_rel": f"{split}/masks/{out_stem}.png",
            "orig_h": im.shape[0],
            "orig_w": im.shape[1],
            "road_ratio": road_ratio,
            "img_bytes": img_buf.tobytes(),
            "mask_bytes": mk_buf.tobytes(),
        },
    )


def verify_and_preview(zip_path, rows):
    """Self-check zip integrity, exact counts, binary mask purity, and render a visual preview."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad_member = zf.testzip()
        assert bad_member is None, f"Corrupt zip member: {bad_member}"
        names = set(zf.namelist())
        for r in rows:
            assert r["img_rel"] in names, f"Missing {r['img_rel']}"
            assert r["mask_rel"] in names, f"Missing {r['mask_rel']}"

        # Decode 40 random samples across splits & sources to verify strict {0, 255} masks and 512x288 shape
        random.seed(42)
        by_group = defaultdict(list)
        for r in rows:
            by_group[(r["split"], r["source"])].append(r)

        preview_picks = []
        checked = 0
        for (sp, src), grp in sorted(by_group.items()):
            samp = random.sample(grp, min(8, len(grp)))
            preview_picks.append((sp, src, samp[0]))
            for r in samp:
                im = cv2.imdecode(np.frombuffer(zf.read(r["img_rel"]), np.uint8), cv2.IMREAD_COLOR)
                mk = cv2.imdecode(np.frombuffer(zf.read(r["mask_rel"]), np.uint8), cv2.IMREAD_UNCHANGED)
                assert im is not None and im.shape == (TARGET_H, TARGET_W, 3), f"Bad img shape: {r['img_rel']}"
                assert mk is not None and mk.shape == (TARGET_H, TARGET_W), f"Bad mask shape: {r['mask_rel']}"
                uniq = set(np.unique(mk).tolist())
                assert uniq.issubset({0, 255}), f"Non-binary mask values {uniq} in {r['mask_rel']}"
                checked += 1

        # Build visual preview montage (1 row per split x source)
        panels = []
        for sp, src, r in preview_picks:
            im = cv2.imdecode(np.frombuffer(zf.read(r["img_rel"]), np.uint8), cv2.IMREAD_COLOR)
            mk = cv2.imdecode(np.frombuffer(zf.read(r["mask_rel"]), np.uint8), cv2.IMREAD_UNCHANGED)
            overlay = im.copy()
            overlay[mk == 255] = (overlay[mk == 255] * 0.5 + np.array([0, 220, 0]) * 0.5).astype(np.uint8)
            label_txt = f"{sp} | {src} | road={r['road_ratio']*100:.1f}%"
            cv2.putText(overlay, label_txt, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            mk_bgr = cv2.cvtColor(mk, cv2.COLOR_GRAY2BGR)
            panels.append(np.hstack([im, overlay, mk_bgr]))

        grid = np.vstack(panels)
        os.makedirs(os.path.dirname(PREVIEW_IMG), exist_ok=True)
        ok, buf = cv2.imencode(".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
        assert ok
        with open(PREVIEW_IMG, "wb") as f:
            f.write(buf.tobytes())
        print(f"Self-check PASSED: testzip OK, {len(rows)} pairs verified in index, {checked} decoded strictly binary 512x288.")
        print(f"Visual preview saved: {PREVIEW_IMG}")


def main():
    t0 = time.time()
    items, skipped = collect_items()
    print(f"Collected {len(items)} candidate pairs. Pre-filter skipped: {dict(skipped)}", flush=True)

    rows = []
    errors = Counter()
    empty_masks = Counter()
    ratio_by_group = defaultdict(list)
    img_bytes_total = 0
    mask_bytes_total = 0

    tmp_zip = OUT_ZIP + ".tmp"
    os.makedirs(os.path.dirname(OUT_ZIP), exist_ok=True)

    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
            for idx, (status, payload) in enumerate(pool.map(process_one, items, chunksize=16), 1):
                if status != "ok":
                    errors[status] += 1
                    continue
                zf.writestr(payload["img_rel"], payload["img_bytes"])
                zf.writestr(payload["mask_rel"], payload["mask_bytes"])
                img_bytes_total += len(payload["img_bytes"])
                mask_bytes_total += len(payload["mask_bytes"])
                if payload["road_ratio"] == 0.0:
                    empty_masks[(payload["split"], payload["source"])] += 1
                ratio_by_group[(payload["split"], payload["source"])].append(payload["road_ratio"])
                rows.append({
                    "split": payload["split"],
                    "source": payload["source"],
                    "sequence": payload["sequence"],
                    "img_rel": payload["img_rel"],
                    "mask_rel": payload["mask_rel"],
                    "road_ratio": round(payload["road_ratio"], 5),
                })
                if idx % 2000 == 0 or idx == len(items):
                    print(f"Processed [{idx:5d}/{len(items)}] ({time.time()-t0:.1f}s)", flush=True)

        # Write manifest.csv
        csv_buf = io.StringIO()
        writer = csv.DictWriter(csv_buf, fieldnames=["split", "source", "sequence", "img_rel", "mask_rel", "road_ratio"])
        writer.writeheader()
        writer.writerows(rows)
        zf.writestr("manifest.csv", csv_buf.getvalue().encode("utf-8"))

        # Compute and write stats.json
        summary = {}
        for (sp, src), ratios in sorted(ratio_by_group.items()):
            summary[f"{sp}/{src}"] = {
                "count": len(ratios),
                "empty_masks": empty_masks[(sp, src)],
                "road_ratio_mean": round(float(np.mean(ratios)), 4),
                "road_ratio_min": round(float(np.min(ratios)), 4),
                "road_ratio_max": round(float(np.max(ratios)), 4),
            }
        stats = {
            "target_size": [TARGET_W, TARGET_H],
            "jpeg_quality": JPEG_QUALITY,
            "total_pairs": len(rows),
            "rgb_mb": round(img_bytes_total / (1024 * 1024), 2),
            "mask_mb": round(mask_bytes_total / (1024 * 1024), 2),
            "skipped": dict(skipped),
            "errors": dict(errors),
            "groups": summary,
        }
        zf.writestr("stats.json", json.dumps(stats, indent=2, ensure_ascii=False).encode("utf-8"))

    os.replace(tmp_zip, OUT_ZIP)
    zip_mb = os.path.getsize(OUT_ZIP) / (1024 * 1024)
    stats["zip_mb"] = round(zip_mb, 2)
    print(f"\nPackaged {OUT_ZIP} ({zip_mb:.2f} MB) in {time.time()-t0:.1f}s")
    print(json.dumps(stats, indent=2, ensure_ascii=False))

    verify_and_preview(OUT_ZIP, rows)


if __name__ == "__main__":
    main()
