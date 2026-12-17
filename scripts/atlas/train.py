#!/usr/bin/env python
"""Atlas step 6: train the atlas.

ConvNeXt-S (DINOv3 initialisation) with the neck and output heads of smearlens/atlas.py, on random 384 px crops at
0.46 um/px of the training tiles (half from expert rectangles), flips as the only augmentation. AdamW (1e-4 backbone,
5e-4 neck and heads, weight decay 0.05), one-cycle schedule, 6,000 steps of batch 16, mixed precision. About 15
minutes on one RTX A5000.

Usage: python scripts/atlas/train.py --tiles atlas_data/tiles --targets atlas_data/targets
       --regions data/A/regions.parquet --out weights/my_atlas.pt
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch

from smearlens.atlas import Atlas
from smearlens.atlas_training import TrainingTiles, atlas_loss, dinov3_convnext_small


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tiles", default="atlas_data/tiles")
    ap.add_argument("--targets", default="atlas_data/targets")
    ap.add_argument("--regions", default="data/A/regions.parquet", help="Cohort A table (its slides are held out)")
    ap.add_argument("--out", default="weights/my_atlas.pt")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    held_out = set(pd.read_parquet(a.regions, columns=["slide"]).slide)
    data = TrainingTiles(a.tiles, a.targets, held_out, n=a.steps * a.batch, seed=a.seed)
    print(f"{len(data.rectangles)} expert rectangles and {len(data.random)} random tiles for training", flush=True)
    loader = torch.utils.data.DataLoader(data, batch_size=a.batch, num_workers=a.workers, drop_last=True,
                                         persistent_workers=a.workers > 0)

    net = Atlas(dinov3_convnext_small()).to(a.device)
    net.cells.bias.data.fill_(-2.19)                          # start at p = 0.1, as usual for the focal loss
    backbone = [p for n, p in net.named_parameters() if n.startswith(("stem", "stages"))]
    rest = [p for n, p in net.named_parameters() if not n.startswith(("stem", "stages"))]
    opt = torch.optim.AdamW([{"params": backbone, "lr": 1e-4}, {"params": rest, "lr": 5e-4}], weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[1e-4, 5e-4], total_steps=a.steps, pct_start=0.05)
    scaler = torch.amp.GradScaler()

    t0, log = time.time(), []
    for step, batch in enumerate(loader):
        x, cells, mask, teacher, dense = (v.to(a.device, non_blocking=True) for v in batch)
        with torch.autocast("cuda", dtype=torch.float16):
            outputs = net(x)
        loss, parts = atlas_loss(outputs, cells, mask, teacher, dense)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        schedule.step()
        if step % 200 == 0:
            log.append({"step": step, **{k: round(v.item(), 4) for k, v in parts.items()},
                        "seconds": round(time.time() - t0)})
            print(log[-1], flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"channels": 128, "state_dict": net.state_dict()}, out)
    out.with_suffix(".log.json").write_text(json.dumps(log))
    print(f"saved {out} after {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
