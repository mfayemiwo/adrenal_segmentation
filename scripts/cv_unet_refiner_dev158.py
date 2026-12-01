#!/usr/bin/env python3
"""Decisive test: can a STRONG analog refiner lift the routed (small) glands at all?

Same tiles, same 5 patient folds, same put-back scoring and same report as
scripts/cv_refiner_dev158.py, so the numbers line up row for row. What changes:

  * a standard 3D U-Net (32-64-128-256 channels, ~5.6M parameters; the
    AdrenaSpike3D refiner has a few thousand)
  * it predicts the gland directly from CT + nnU-Net probability, instead of a
    small residual nudge that starts as "copy nnU-Net"
  * random 40^3 sub-crops for spatial augmentation, intensity jitter, no flips
  * arm `unet:oversampled` draws routed glands 4x as often as the others, so
    training concentrates on the glands that are actually wrong

Decision rule (fixed before seeing results): if neither arm improves the
routed glands by at least +0.02 with a 95% CI above zero, refinement of 1.5 mm
TotalSegmentator data is information-limited and refiner work (spiking or not)
stops on this data. If one does, a matched spiking version of THAT refiner is
the next experiment.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cv_refiner_dev158 import SEED, full_dice, load_tiles, loss_fn, report  # noqa: E402

CROP = 40


def block(cin, cout):
    return nn.Sequential(
        nn.Conv3d(cin, cout, 3, padding=1, bias=False), nn.InstanceNorm3d(cout, affine=True), nn.LeakyReLU(0.01, True),
        nn.Conv3d(cout, cout, 3, padding=1, bias=False), nn.InstanceNorm3d(cout, affine=True), nn.LeakyReLU(0.01, True))


class UNet3D(nn.Module):
    def __init__(self, cin=2, widths=(32, 64, 128, 256)):
        super().__init__()
        self.down = nn.ModuleList()
        c = cin
        for w in widths:
            self.down.append(block(c, w))
            c = w
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for w in reversed(widths[:-1]):
            self.up.append(nn.ConvTranspose3d(c, w, 2, stride=2))
            self.dec.append(block(2 * w, w))
            c = w
        self.head = nn.Conv3d(c, 1, 1)

    def forward(self, x):
        skips = []
        for i, d in enumerate(self.down):
            x = d(x)
            if i < len(self.down) - 1:
                skips.append(x)
                x = nn.functional.max_pool3d(x, 2)
        for up, dec in zip(self.up, self.dec):
            x = up(x)
            x = dec(torch.cat((x, skips.pop()), 1))
        return self.head(x)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tiles", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", default="unet:uniform,unet:oversampled")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--iterations", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("GPU not visible - run inside the sbatch job (or --device cpu for a smoke test)")
    manifest = json.loads((a.tiles / "manifest.json").read_text())
    if not manifest.get("out_of_fold_training_probabilities"):
        raise SystemExit("tiles are not marked out-of-fold for the backbone")
    tiles = load_tiles(a.tiles)
    names = sorted(tiles)
    patients = sorted({n.rsplit("_g", 1)[0] for n in names})
    order = np.random.default_rng(SEED).permutation(len(patients))
    fold_of = {patients[j]: k % a.folds for k, j in enumerate(order)}   # identical folds to cv_refiner_dev158
    a.out.mkdir(parents=True, exist_ok=True)

    def to_dev(x):
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(a.device)

    def sample(keys, weights, g):
        pick = g.choice(len(keys), a.batch_size, p=weights)
        xs, ys = [], []
        for i in pick:
            t = tiles[keys[i]]
            n = t["ct"].shape[0]
            o = g.integers(0, n - CROP + 1, 3)
            sl = tuple(slice(int(s), int(s) + CROP) for s in o)
            ct = t["ct"][sl].astype(np.float32) * (1 + g.uniform(-.1, .1)) + g.uniform(-.1, .1)
            xs.append(np.stack((ct, t["prob"][sl].astype(np.float32))))
            ys.append(t["mask"][sl][None].astype(np.float32))
        return to_dev(np.stack(xs)), to_dev(np.stack(ys))

    rows = []
    for arm in a.arms.split(","):
        mode = arm.split(":")[1]
        for fold in range(a.folds):
            train = [n for n in names if fold_of[n.rsplit("_g", 1)[0]] != fold]
            test = [n for n in names if fold_of[n.rsplit("_g", 1)[0]] == fold]
            w = np.array([4.0 if (mode == "oversampled" and bool(tiles[k]["routed"])) else 1.0 for k in train])
            w /= w.sum()
            torch.manual_seed(2000 + fold)
            g = np.random.default_rng(2000 + fold)
            model = UNet3D().to(a.device)
            opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iterations)
            t0, losses = time.time(), []
            model.train()
            for it in range(a.iterations):
                x, y = sample(train, w, g)
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(x), y)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss {arm} fold {fold}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                losses.append(float(loss))
            model.eval()
            with torch.no_grad():
                for k in test:
                    t = tiles[k]
                    x = to_dev(np.stack((t["ct"].astype(np.float32), t["prob"].astype(np.float32)))[None])
                    out = model(x).sigmoid()[0, 0].cpu().numpy()
                    rows.append(dict(arm=arm, fold=fold, case=k.rsplit("_g", 1)[0],
                                     side="left" if k.endswith("_g1") else "right",
                                     routed=bool(t["routed"]), pred_mm3=float(t["pred_mm3"]),
                                     baseline_dice=float(t["baseline_dice"]),
                                     roundtrip_dice=full_dice(t, t["prob"].astype(np.float32)),
                                     refined_dice=full_dice(t, out), spike_rate=float("nan")))
            print(f"{arm} fold {fold}: last-500 train loss {np.mean(losses[-500:]):.4f} | "
                  f"{len(train)} train / {len(test)} held-out glands | {time.time() - t0:.0f}s", flush=True)
    n_params = sum(p.numel() for p in UNet3D().parameters())
    print(f"\nrefiner parameters: {n_params:,}")
    report(rows, a.out)
    routed = [r for r in rows if r["routed"]]
    print("\nDecision rule: continue refiner work only if an arm improves routed glands by >= +0.02 "
          "with its 95% CI above zero (see 'routed delta' column).")
    for arm in dict.fromkeys(r["arm"] for r in rows):
        d = np.mean([r["refined_dice"] - r["baseline_dice"] for r in routed if r["arm"] == arm])
        print(f"  {arm}: routed mean change {d:+.4f}")


if __name__ == "__main__":
    main()
