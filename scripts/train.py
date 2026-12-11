"""农田/非结构化道路分割 U-Net 训练脚本（支持 CUDA AMP 混合精度、断点续训与最优阈值 τ 寻优）。"""
import argparse
import csv
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # 无头后端，确保在 Linux/Colab 无显示器环境下正常保存曲线图
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

# 将仓库根目录加入模块搜索路径，确保从任意工作目录执行均可正确导入 src.*
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import RoadSegDataset
from src.models import BCEDiceLoss, build_model


def seed_everything(seed: int = 42):
    """固定 Python / NumPy / PyTorch 随机种子以保证对比实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_size(s: str):
    """解析 '宽x高' 字符串，并校验能被 16 整除（4 次下采样要求）。"""
    w, h = s.lower().split("x")
    w, h = int(w), int(h)
    assert w % 16 == 0 and h % 16 == 0, f"img-size {w}x{h} must be divisible by 16"
    return (w, h)


@torch.no_grad()
def validate(model, loader, criterion, device, tau: float = 0.5, use_amp: bool = True):
    """在验证集上统计整体与各数据来源（ORFD / Agroscapes）的 Loss、IoU 与 Dice。"""
    model.eval()
    loss_sum, n_batches = 0.0, 0
    stats = defaultdict(lambda: [0.0, 0.0, 0.0])  # 各分组累计 [TP, FP, FN]

    for imgs, masks, sources, _ in loader:
        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(imgs)
            loss = criterion(logits, masks)
        loss_sum += float(loss.item())
        n_batches += 1

        preds = (torch.sigmoid(logits) >= tau).float()
        for i, src in enumerate(sources):
            p, g = preds[i], masks[i]
            tp = float((p * g).sum().item())
            fp = float((p * (1.0 - g)).sum().item())
            fn = float(((1.0 - p) * g).sum().item())
            for key in ("all", src):
                stats[key][0] += tp
                stats[key][1] += fp
                stats[key][2] += fn

    metrics = {}
    for key, (tp, fp, fn) in stats.items():
        iou = tp / max(tp + fp + fn, 1e-6)
        dice = (2.0 * tp) / max(2.0 * tp + fp + fn, 1e-6)
        metrics[key] = {"iou": iou, "dice": dice}
    return loss_sum / max(n_batches, 1), metrics


@torch.no_grad()
def search_best_tau(model, loader, device, use_amp: bool = True, focus_source: str = "orfd"):
    """在验证集上网格搜索最优二值化概率阈值 τ ∈ [0.30, 0.70]（对应开题报告式 1）。"""
    model.eval()
    taus = [round(0.30 + 0.05 * i, 2) for i in range(9)]
    tp_fp_fn = {t: [0.0, 0.0, 0.0] for t in taus}

    for imgs, masks, sources, _ in loader:
        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            probs = torch.sigmoid(model(imgs))
        # 默认仅在 ORFD 验证集上寻优，避免接触与农田测试集同序列（GH010041）的自动标注
        keep = [i for i, s in enumerate(sources) if focus_source == "all" or s == focus_source]
        if not keep:
            keep = list(range(len(sources)))
        p_sub = probs[keep]
        m_sub = masks[keep]
        for t in taus:
            pred = (p_sub >= t).float()
            tp_fp_fn[t][0] += float((pred * m_sub).sum().item())
            tp_fp_fn[t][1] += float((pred * (1.0 - m_sub)).sum().item())
            tp_fp_fn[t][2] += float(((1.0 - pred) * m_sub).sum().item())

    curve = {}
    best_t, best_iou = 0.5, -1.0
    for t in taus:
        tp, fp, fn = tp_fp_fn[t]
        iou = tp / max(tp + fp + fn, 1e-6)
        curve[str(t)] = round(iou, 5)
        if iou > best_iou:
            best_iou = iou
            best_t = t
    return best_t, best_iou, curve


def plot_history(history, out_path: str):
    """绘制训练/验证 Loss 与分源 Val IoU 双子图收敛曲线并保存。"""
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="Train Loss")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss Curve")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, [h["val_iou"] for h in history], label="Val IoU (All)")
    if any(h["val_iou_orfd"] > 0 for h in history):
        axes[1].plot(epochs, [h["val_iou_orfd"] for h in history], "--", label="Val IoU (ORFD)")
    if any(h["val_iou_agro"] > 0 for h in history):
        axes[1].plot(epochs, [h["val_iou_agro"] for h in history], ":", label="Val IoU (Agroscapes)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("IoU")
    axes[1].set_title("Validation IoU Curve")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="训练农田/非结构化道路语义分割 U-Net 模型")
    ap.add_argument("--data-dir", required=True, help="解压后的数据集目录（需包含 manifest.csv）")
    ap.add_argument("--out-dir", required=True, help="权重、曲线与日志输出目录（Colab 中建议指向 Drive）")
    ap.add_argument("--arch", choices=["lite", "std"], default="lite", help="模型架构：lite(1.96M) 或 std(31.38M)")
    ap.add_argument("--img-size", default="320x192", help="训练分辨率 宽x高，须为 16 的倍数（如 320x192）")
    ap.add_argument("--alpha", type=float, default=0.5, help="BCE+Dice 中 BCE 权重（设为 1.0 为纯 BCE 消融）")
    ap.add_argument("--sources", default="all", help="训练数据来源：all(联合) 或 orfd(仅 ORFD 消融)")
    ap.add_argument("--epochs", type=int, default=30, help="总训练轮数")
    ap.add_argument("--batch-size", type=int, default=32, help="批大小")
    ap.add_argument("--lr", type=float, default=1e-3, help="初始学习率")
    ap.add_argument("--workers", type=int, default=4, help="DataLoader 进程数（Windows 建议 0~2）")
    ap.add_argument("--seed", type=int, default=42, help="随机种子")
    ap.add_argument("--resume", action="store_true", help="若 out-dir/last.pt 存在则自动断点续训")
    ap.add_argument("--max-samples", type=int, default=0, help="限制每划分最大样本数（>0 用于快速冒烟调试）")
    args = ap.parse_args()

    seed_everything(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    img_size = parse_size(args.img_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    train_ds = RoadSegDataset(args.data_dir, "train", img_size=img_size, sources=args.sources, augment=True, max_samples=args.max_samples or None)
    val_ds = RoadSegDataset(args.data_dir, "val", img_size=img_size, sources="all", augment=False, max_samples=args.max_samples or None)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=use_amp, drop_last=len(train_ds) >= args.batch_size)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=use_amp)

    model = build_model(args.arch).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    criterion = BCEDiceLoss(alpha=args.alpha)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    best_iou = -1.0
    history = []
    last_ckpt = os.path.join(args.out_dir, "last.pt")
    best_ckpt = os.path.join(args.out_dir, "best.pt")

    # 断点恢复：重新加载模型、优化器、学习率调度器与历史日志
    if args.resume and os.path.exists(last_ckpt):
        ck = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_epoch = ck["epoch"] + 1
        best_iou = ck.get("best_iou", -1.0)
        history = ck.get("history", [])
        print(f"Resumed from epoch {ck['epoch']} (best_iou={best_iou:.4f})", flush=True)

    print(
        f"Device={device} (AMP={use_amp}) | arch={args.arch} ({n_params/1e6:.2f}M params) | "
        f"size={img_size[0]}x{img_size[1]} | alpha={args.alpha} | sources={args.sources} | "
        f"train={len(train_ds)}, val={len(val_ds)}",
        flush=True,
    )

    t_start = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        model.train()
        loss_sum, steps = 0.0, 0
        for imgs, masks, _, _ in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(imgs)
                loss = criterion(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item())
            steps += 1
        scheduler.step()

        train_loss = loss_sum / max(steps, 1)
        val_loss, val_m = validate(model, val_loader, criterion, device, tau=0.5, use_amp=use_amp)
        val_iou = val_m["all"]["iou"]
        val_dice = val_m["all"]["dice"]
        val_orfd = val_m.get("orfd", {}).get("iou", 0.0)
        val_agro = val_m.get("agroscapes_auto", {}).get("iou", 0.0)
        lr_now = optimizer.param_groups[0]["lr"]

        row = {
            "epoch": epoch,
            "lr": round(lr_now, 6),
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "val_iou": round(val_iou, 5),
            "val_dice": round(val_dice, 5),
            "val_iou_orfd": round(val_orfd, 5),
            "val_iou_agro": round(val_agro, 5),
            "sec": round(time.time() - t0, 1),
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} ({row['sec']:4.1f}s) | "
            f"loss {train_loss:.4f}/{val_loss:.4f} | "
            f"val IoU {val_iou:.4f} (ORFD {val_orfd:.4f}, Agro {val_agro:.4f}) | Dice {val_dice:.4f}",
            flush=True,
        )

        # 每轮落盘 last.pt 与 history.csv，防止 Colab 意外断开丢失训练进度
        meta = {"arch": args.arch, "img_size": list(img_size), "alpha": args.alpha, "sources": args.sources, "best_tau": 0.5}
        torch.save(
            {**meta, "epoch": epoch, "best_iou": max(best_iou, val_iou), "model": model.state_dict(),
             "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "history": history},
            last_ckpt,
        )
        if val_iou > best_iou:
            best_iou = val_iou
            torch.save({**meta, "epoch": epoch, "best_iou": best_iou, "model": model.state_dict()}, best_ckpt)

        with open(os.path.join(args.out_dir, "history.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            w.writeheader()
            w.writerows(history)

    # 训练结束后在 ORFD 验证集上搜索最优阈值 τ 并写回 best.pt
    best_state = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(best_state["model"])
    best_tau, tau_iou, tau_curve = search_best_tau(model, val_loader, device, use_amp=use_amp, focus_source="orfd")
    best_state["best_tau"] = best_tau
    torch.save(best_state, best_ckpt)

    plot_history(history, os.path.join(args.out_dir, "loss_iou_curve.png"))
    summary = {
        "arch": args.arch,
        "params_M": round(n_params / 1e6, 3),
        "img_size": list(img_size),
        "alpha": args.alpha,
        "sources": args.sources,
        "epochs": args.epochs,
        "best_epoch": best_state["epoch"],
        "best_val_iou_at_0.5": round(best_iou, 5),
        "best_tau_orfd_val": best_tau,
        "best_orfd_val_iou_at_tau": round(tau_iou, 5),
        "tau_curve_orfd_val": tau_curve,
        "total_train_sec": round(time.time() - t_start, 1),
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nTraining DONE in {summary['total_train_sec']}s | best_epoch={best_state['epoch']} | best_val_iou={best_iou:.4f} | best_tau={best_tau}", flush=True)


if __name__ == "__main__":
    main()
