"""道路分割 U-Net 模型（轻量版/标准版）与 BCE+Dice 联合损失（对应开题报告式 2）。"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """U-Net 基础双卷积块：两次 3x3 卷积 + BN + ReLU，保持特征图空间尺寸不变。"""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        # 使用 BatchNorm 时卷积偏置冗余，设 bias=False 便于导出 TensorRT 时做 Conv+BN 融合
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UpBlock(nn.Module):
    """解码器上采样块：双线性插值 2 倍上采样 + 跳跃连接拼接 + 双卷积。

    选用双线性插值而非反卷积，可消除棋盘伪影并保证 Jetson Nano TensorRT FP16 导出稳定。
    """

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = DoubleConv(in_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # 与同尺度编码器特征沿通道维拼接，保留道路左右边界的空间细节
        return self.conv(torch.cat([skip, x], dim=1))


class RoadUNet(nn.Module):
    """四级编码器-解码器 U-Net，输出单通道道路 Logits（未经过 Sigmoid）。

    - arch='lite' -> base_ch=16（通道 16-32-64-128-256，约 1.96M 参数，面向 Jetson Nano 实时部署）
    - arch='std'  -> base_ch=64（通道 64-128-256-512-1024，约 31.38M 参数，标准 U-Net 对照基线）
    输入高宽须能被 16 整除（如 320x192 或 512x288）。
    """

    def __init__(self, base_ch: int = 16):
        super().__init__()
        c1, c2, c3, c4, c5 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8, base_ch * 16
        # 编码器下采样路径：逐级提取高层语义，区分可通行路面与树影/杂草/天空
        self.enc1 = DoubleConv(3, c1)
        self.enc2 = DoubleConv(c1, c2)
        self.enc3 = DoubleConv(c2, c3)
        self.enc4 = DoubleConv(c3, c4)
        self.bottleneck = DoubleConv(c4, c5)
        self.pool = nn.MaxPool2d(2)

        # 解码器上采样路径：融合跳跃连接恢复像素级道路掩码分辨率
        self.up4 = UpBlock(c5, c4, c4)
        self.up3 = UpBlock(c4, c3, c3)
        self.up2 = UpBlock(c3, c2, c2)
        self.up1 = UpBlock(c2, c1, c1)
        self.head = nn.Conv2d(c1, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool(s1))
        s3 = self.enc3(self.pool(s2))
        s4 = self.enc4(self.pool(s3))
        b = self.bottleneck(self.pool(s4))
        x = self.up4(b, s4)
        x = self.up3(x, s3)
        x = self.up2(x, s2)
        x = self.up1(x, s1)
        return self.head(x)


def build_model(arch: str = "lite") -> nn.Module:
    """按配置名称构建轻量版（lite）或标准版（std）道路分割 U-Net。"""
    if arch == "lite":
        return RoadUNet(base_ch=16)
    if arch == "std":
        return RoadUNet(base_ch=64)
    raise ValueError(f"Unknown arch '{arch}', expected 'lite' or 'std'.")


class BCEDiceLoss(nn.Module):
    """加权二元交叉熵 + Soft Dice 联合损失（对应开题报告式 2）。

    L = alpha * L_BCE + (1 - alpha) * L_Dice
    其中 BCE 保障逐像素分类梯度平稳，Dice 直接优化道路区域重叠度以缓解前景背景不平衡；
    设置 alpha=1.0 时自动退化为纯 BCE，用于论文损失函数消融实验。
    """

    def __init__(self, alpha: float = 0.5, eps: float = 1e-6):
        super().__init__()
        self.alpha = float(alpha)
        self.eps = float(eps)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # 使用 with_logits 版本在 AMP 混合精度下数值更稳定
        bce = F.binary_cross_entropy_with_logits(logits, targets)
        if self.alpha >= 1.0:
            return bce
        probs = torch.sigmoid(logits)
        inter = (probs * targets).sum(dim=(1, 2, 3))
        denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
        dice_loss = 1.0 - ((2.0 * inter + self.eps) / (denom + self.eps)).mean()
        return self.alpha * bce + (1.0 - self.alpha) * dice_loss
