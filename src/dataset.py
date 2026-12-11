"""统一 ORFD + Agroscapes 二分类道路分割数据集读取与在线增强（基于 manifest.csv）。"""
import csv
import os
import random
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

# ImageNet 通道归一化均值与标准差（RGB 顺序，推理脚本需保持完全一致）
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_manifest(data_dir: str, split: str, sources: str = "all") -> List[dict]:
    """按划分（train/val/test）与数据来源过滤样本索引。

    sources='all' 保留全部来源，'orfd' 仅保留 ORFD，也可传入逗号分隔的来源名（如 'agroscapes_manual'）。
    """
    manifest_path = os.path.join(data_dir, "manifest.csv")
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"manifest.csv not found in {data_dir}")

    allowed = None if sources == "all" else {s.strip() for s in sources.split(",") if s.strip()}
    rows = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] != split:
                continue
            if allowed is not None and r["source"] not in allowed:
                continue
            rows.append(r)
    return rows


def augment_pair(img: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """在线同步数据增强（对应开题报告第 3.2 节）：水平翻转、亮度对比度、小角度旋转与模糊。"""
    # 1. 左右镜像翻转：道路通道天然左右对称，可无损翻倍样本多样性
    if random.random() < 0.5:
        img = cv2.flip(img, 1)
        mask = cv2.flip(mask, 1)

    # 2. 亮度与对比度扰动：模拟果园强光、树冠阴影及阴晴变化
    if random.random() < 0.7:
        alpha = random.uniform(0.75, 1.25)
        beta = random.uniform(-25.0, 25.0)
        img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    # 3. 小角度旋转（±10°）：模拟田间不平路面引起的车体横滚与视角偏斜
    # 注意掩码必须用最近邻插值（INTER_NEAREST）防止边界产生非 0/255 伪影
    if random.random() < 0.5:
        h, w = img.shape[:2]
        angle = random.uniform(-10.0, 10.0)
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, 1.0)
        img = cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        mask = cv2.warpAffine(mask, mat, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # 4. 适度高斯模糊：模拟农机低速颠簸导致的轻度运动模糊
    if random.random() < 0.25:
        k = random.choice((3, 5))
        img = cv2.GaussianBlur(img, (k, k), 0)

    return img, mask


class RoadSegDataset(Dataset):
    """道路语义分割 PyTorch Dataset，返回 (归一化图像张量, 二值掩码张量, 来源标签, 相对路径)。"""

    def __init__(
        self,
        data_dir: str,
        split: str,
        img_size: Tuple[int, int] = (320, 192),
        sources: str = "all",
        augment: bool = False,
        max_samples: Optional[int] = None,
    ):
        self.data_dir = data_dir
        self.split = split
        self.img_w, self.img_h = img_size
        self.augment = augment
        rows = load_manifest(data_dir, split, sources=sources)
        if max_samples is not None and max_samples > 0 and len(rows) > max_samples:
            # 固定随机种子抽样，便于快速冒烟调试时结果可复现
            rng = random.Random(42)
            rows = rng.sample(rows, max_samples)
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        img_path = os.path.join(self.data_dir, r["img_rel"])
        mask_path = os.path.join(self.data_dir, r["mask_rel"])

        # 使用 np.fromfile + cv2.imdecode 替代 cv2.imread，兼容 Windows 中文路径
        img_bgr = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise RuntimeError(f"Failed to read image: {img_path}")
        mask = cv2.imdecode(np.fromfile(mask_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError(f"Failed to read mask: {mask_path}")

        if (img_bgr.shape[1], img_bgr.shape[0]) != (self.img_w, self.img_h):
            img_bgr = cv2.resize(img_bgr, (self.img_w, self.img_h), interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, (self.img_w, self.img_h), interpolation=cv2.INTER_NEAREST)

        if self.augment:
            img_bgr, mask = augment_pair(img_bgr, mask)

        # BGR -> RGB -> [0, 1] -> ImageNet 标准化 -> CHW 张量
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img_norm = (img_rgb - IMAGENET_MEAN) / IMAGENET_STD
        img_t = torch.from_numpy(img_norm.transpose(2, 0, 1))
        mask_t = torch.from_numpy((mask > 127).astype(np.float32))[None, :, :]

        return img_t, mask_t, r["source"], r["img_rel"]
