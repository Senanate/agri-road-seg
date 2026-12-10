"""U-Net (Standard & Lightweight for Jetson Nano TensorRT) and BCE+Dice loss (Proposal Eq. 2)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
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
    """Bilinear upsampling + skip concat + DoubleConv (clean ONNX/TensorRT FP16 export)."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = DoubleConv(in_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        return self.conv(torch.cat([skip, x], dim=1))


class RoadUNet(nn.Module):
    """4-stage encoder-decoder U-Net outputting 1-channel road logits.

    - arch='lite' -> base_ch=16 (16-32-64-128-256, ~1.94M params, Jetson Nano TensorRT target)
    - arch='std'  -> base_ch=64 (64-128-256-512-1024, ~31.0M params, standard U-Net baseline)
    """

    def __init__(self, base_ch: int = 16):
        super().__init__()
        c1, c2, c3, c4, c5 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8, base_ch * 16
        self.enc1 = DoubleConv(3, c1)
        self.enc2 = DoubleConv(c1, c2)
        self.enc3 = DoubleConv(c2, c3)
        self.enc4 = DoubleConv(c3, c4)
        self.bottleneck = DoubleConv(c4, c5)
        self.pool = nn.MaxPool2d(2)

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
    if arch == "lite":
        return RoadUNet(base_ch=16)
    if arch == "std":
        return RoadUNet(base_ch=64)
    raise ValueError(f"Unknown arch '{arch}', expected 'lite' or 'std'.")


class BCEDiceLoss(nn.Module):
    """Weighted BCE + Soft Dice loss (Proposal Eq. 2): L = alpha * L_BCE + (1 - alpha) * L_Dice.

    Set alpha=1.0 for pure BCE ablation.
    """

    def __init__(self, alpha: float = 0.5, eps: float = 1e-6):
        super().__init__()
        self.alpha = float(alpha)
        self.eps = float(eps)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets)
        if self.alpha >= 1.0:
            return bce
        probs = torch.sigmoid(logits)
        inter = (probs * targets).sum(dim=(1, 2, 3))
        denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
        dice_loss = 1.0 - ((2.0 * inter + self.eps) / (denom + self.eps)).mean()
        return self.alpha * bce + (1.0 - self.alpha) * dice_loss
