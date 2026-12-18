"""Small CNN trained from scratch (no pretrained weights)."""
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from common import CROP



class OrientNet(nn.Module):
    def __init__(self, n_classes=5):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.f = nn.Sequential(block(1, 16), block(16, 32), block(32, 64), block(64, 64))   # 64 -> 4
        self.drop = nn.Dropout(0.5)
        self.fc = nn.Linear(64, n_classes)

    def forward(self, x):
        x = (x - x.mean((1, 2, 3), keepdim=True)) / (x.std((1, 2, 3), keepdim=True) + 1e-3)   # per-image normalisation
        x = self.f(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(self.drop(x))


def to_tensor(X):
    return torch.from_numpy(np.asarray(X, np.float32) / 255.0).unsqueeze(1)


def augment(xb, yb, g):
    """xb: (B,1,H,W) in 0..1. Strong augmentation because the dataset has very few distinct people/takes:
    horizontal flip (swapping left/right), random scale/rotation/shift, brightness/contrast/gamma, blur, cutout, noise."""
    B = xb.shape[0]
    flip = torch.rand(B, generator=g) < 0.5
    xb = torch.where(flip[:, None, None, None], xb.flip(3), xb)
    yb = yb.clone()
    m2, m3 = (yb == 2) & flip, (yb == 3) & flip     # flipping swaps the student's left and right
    yb[m2], yb[m3] = 3, 2
    r = lambda lo, hi: lo + (hi - lo) * torch.rand(B, generator=g)
    s, a = r(0.85, 1.2), r(-0.15, 0.15)
    tx, ty = r(-0.15, 0.15), r(-0.15, 0.15)
    theta = torch.zeros(B, 2, 3)
    theta[:, 0, 0], theta[:, 0, 1], theta[:, 0, 2] = s * torch.cos(a), -s * torch.sin(a), tx
    theta[:, 1, 0], theta[:, 1, 1], theta[:, 1, 2] = s * torch.sin(a), s * torch.cos(a), ty
    out = F.grid_sample(xb, F.affine_grid(theta, xb.shape, align_corners=False), padding_mode="border", align_corners=False)
    c = r(0.5, 1.5).view(B, 1, 1, 1); b = r(-0.2, 0.2).view(B, 1, 1, 1); gm = r(0.7, 1.4).view(B, 1, 1, 1)
    out = (((out.clamp(0, 1) ** gm) - 0.5) * c + 0.5 + b).clamp(0, 1)
    blur = torch.rand(B, generator=g) < 0.3
    out = torch.where(blur[:, None, None, None], F.avg_pool2d(out, 3, 1, 1), out)
    H = out.shape[-1]
    for i in range(B):                                                  # cutout: hide a random patch
        if torch.rand(1, generator=g) < 0.5:
            h, w = [int(v) for v in torch.randint(H // 8, H // 3, (2,), generator=g)]
            y0, x0 = [int(v) for v in torch.randint(0, H - h, (1,), generator=g)], [int(v) for v in torch.randint(0, H - w, (1,), generator=g)]
            out[i, :, y0[0]:y0[0] + h, x0[0]:x0[0] + w] = out[i].mean()
    return (out + 0.03 * torch.randn(out.shape, generator=g)).clamp(0, 1), yb
