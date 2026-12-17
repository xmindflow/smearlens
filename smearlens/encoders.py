"""The two frozen region encoders (views) of SmearLens. Input: 176.64 um crops at 224 x 224 pixels.

  uni       UNI ViT-L/16, class token (1024). Gated on Hugging Face (MahmoodLab/uni): accept its licence first.
  dinov3_l  DINOv3 ViT-L/16, class token and mean patch token (2048). Runs in float32, as it overflows in float16.
"""
from __future__ import annotations

import numpy as np
import torch

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def _uni():
    import timm
    return timm.create_model("hf-hub:MahmoodLab/uni", pretrained=True, init_values=1e-5, dynamic_img_size=True)


class _DINOv3(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import AutoModel
        self.model = AutoModel.from_pretrained("facebook/dinov3-vitl16-pretrain-lvd1689m")
        self.n_registers = getattr(self.model.config, "num_register_tokens", 4)

    def forward(self, x):
        h = self.model(pixel_values=x).last_hidden_state
        return torch.cat([h[:, 0], h[:, 1 + self.n_registers:].mean(1)], 1)


class Encoders:
    """Embeds crops with both views: (n, 224, 224, 3) uint8 -> {"uni": (n, 1024), "dinov3_l": (n, 2048)}."""

    def __init__(self, device="cuda"):
        self.device = device
        self.nets = {"uni": _uni().to(device).eval().half(), "dinov3_l": _DINOv3().to(device).eval()}
        self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, crops, batch=64):
        out = {name: [] for name in self.nets}
        for b in range(0, len(crops), batch):
            x = torch.from_numpy(np.ascontiguousarray(crops[b:b + batch])).to(self.device).permute(0, 3, 1, 2).float()
            x = (x / 255.0 - self.mean) / self.std
            out["uni"].append(self.nets["uni"](x.half()).float().cpu().numpy())
            out["dinov3_l"].append(self.nets["dinov3_l"](x).float().cpu().numpy())
        return {name: np.concatenate(v).astype(np.float16) for name, v in out.items()}
