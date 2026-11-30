#!/usr/bin/env python3
"""Patient-level 5-fold cross-validation of the AdrenaSpike3D refiner on dev158.

Matched arms, identical folds, data, seeds, epochs and optimiser:
  analog:gate    analog leaky units, original uncertainty gate
  snn:gate       spiking LIF units,  original uncertainty gate
  analog:nogate  analog, correction allowed everywhere in the tile
  snn:nogate     spiking, correction allowed everywhere in the tile

The uncertainty gate only lets the refiner act where nnU-Net is unsure; the
dev158 postprocessing sweep showed the small-gland misses are CONFIDENT misses,
so the no-gate arms test whether removing that restriction matters.

No early stopping on the held-out fold: every model trains for a fixed number
of epochs and the final weights predict the held-out patients once. Refined
tiles are put back on the ORIGINAL grid and scored as full-volume gland Dice,
so numbers are directly comparable with nnU-Net's 0.8527.

Report: every gland, routed glands only (nnU-Net predicted volume below the
cut-off stored in the tile manifest), and the patient-level bilateral mean
under the policy "refine routed glands, keep nnU-Net for the rest".
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.models.adrenaspike3d import AdrenaSpike3D  # noqa: E402

SEED = 20261130


def loss_fn(logits, y):
    bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=logits.new_tensor(4.0))
    p = logits.sigmoid()
    dice = 1 - ((2 * (p * y).sum((2, 3, 4)) + 1) / (p.sum((2, 3, 4)) + y.sum((2, 3, 4)) + 1)).mean()
    return bce + dice


def resize_to(a, shape, order):
    out = ndimage.zoom(a, [s / n for s, n in zip(shape, a.shape)], order=order)
    fixed = np.zeros(shape, out.dtype)
    sl = tuple(slice(0, min(s, o)) for s, o in zip(shape, out.shape))
    fixed[sl] = out[sl]
    return fixed


def full_dice(t, refined_tile):
    """Put a refined probability tile back on the original grid and score the whole gland."""
    inv = np.argsort(t["perm"])
    back = resize_to(refined_tile.transpose(inv), tuple(t["box_size"]), order=1) >= 0.5
    ref_in = int(t["ref_box"].sum())
    tp_in = int(np.logical_and(back, t["ref_box"] > 0).sum())
    pred_in = int(back.sum())
    ref, pred = int(t["ref_out"]) + ref_in, int(t["pred_out"]) + pred_in
    return 2 * (int(t["tp_out"]) + tp_in) / (ref + pred) if ref + pred else 1.0


def load_tiles(folder):
    tiles = {}
    for f in sorted(folder.glob("*_g[12].npz")):
        with np.load(f) as z:
            tiles[f.stem] = {k: z[k] for k in z.files}
    if not tiles:
        raise SystemExit(f"no tiles in {folder}")
    return tiles


def boot_ci(v, groups, rng, n=10_000):
    """Patient bootstrap CI of a mean over glands (resample patients, keep their glands together)."""
    pats = sorted(set(groups))
    idx = {p: [i for i, g in enumerate(groups) if g == p] for p in pats}
    means = []
    for _ in range(n):
        pick = rng.choice(len(pats), len(pats))
        sel = [i for k in pick for i in idx[pats[k]]]
        means.append(np.mean(v[sel]))
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tiles", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", default="analog:gate,snn:gate,analog:nogate,snn:nogate")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke-test", action="store_true", help="2 folds x 2 epochs, to check the pipeline")
    a = ap.parse_args()
    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("GPU not visible - run inside the sbatch job (or pass --device cpu for a smoke test)")
    if a.smoke_test:
        a.folds, a.epochs = 2, 2
    manifest = json.loads((a.tiles / "manifest.json").read_text())
    if not manifest.get("out_of_fold_training_probabilities"):
        raise SystemExit("tiles are not marked out-of-fold for the backbone - refusing to train on in-sample probabilities")
    thr = float(manifest["operating_threshold"])
    tiles = load_tiles(a.tiles)
    names = sorted(tiles)
    patients = sorted({n.rsplit("_g", 1)[0] for n in names})
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(patients))
    fold_of = {patients[j]: k % a.folds for k, j in enumerate(order)}
    a.out.mkdir(parents=True, exist_ok=True)
    arms = [tuple(x.split(":")) for x in a.arms.split(",")]

    def batch(keys, train):
        ct = np.stack([tiles[k]["ct"].astype(np.float32) for k in keys])[:, None]
        p = np.stack([tiles[k]["prob"].astype(np.float32) for k in keys])[:, None]
        y = np.stack([tiles[k]["mask"].astype(np.float32) for k in keys])[:, None]
        if train:   # intensity jitter only - no flips (left/right glands differ in shape)
            g = np.random.default_rng()
            ct = ct * (1 + g.uniform(-.1, .1, (len(keys), 1, 1, 1, 1))) + g.uniform(-.1, .1, (len(keys), 1, 1, 1, 1))
        return [torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(a.device) for x in (ct, p, y)]

    rows = []
    for variant, gate in arms:
        for fold in range(a.folds):
            train_keys = [n for n in names if fold_of[n.rsplit("_g", 1)[0]] != fold]
            test_keys = [n for n in names if fold_of[n.rsplit("_g", 1)[0]] == fold]
            torch.manual_seed(1000 + fold)
            np.random.seed(1000 + fold)
            model = AdrenaSpike3D(variant).to(a.device)
            opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
            t0 = time.time()
            for epoch in range(a.epochs):
                model.train()
                perm = np.random.permutation(len(train_keys))
                losses = []
                for s in range(0, len(perm), a.batch_size):
                    ct, p, y = batch([train_keys[i] for i in perm[s:s + a.batch_size]], True)
                    opt.zero_grad(set_to_none=True)
                    loss = loss_fn(model(ct, p, operating_threshold=thr, use_gate=(gate == "gate")), y)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"non-finite loss {variant}:{gate} fold {fold}")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    losses.append(float(loss))
            model.eval()
            with torch.no_grad():
                for k in test_keys:
                    ct, p, _ = batch([k], False)
                    out = model(ct, p, operating_threshold=thr, use_gate=(gate == "gate")).sigmoid()[0, 0].cpu().numpy()
                    t = tiles[k]
                    rows.append(dict(arm=f"{variant}:{gate}", fold=fold, case=k.rsplit("_g", 1)[0],
                                     side="left" if k.endswith("_g1") else "right",
                                     routed=bool(t["routed"]), pred_mm3=float(t["pred_mm3"]),
                                     baseline_dice=float(t["baseline_dice"]),
                                     roundtrip_dice=full_dice(t, t["prob"].astype(np.float32)),
                                     refined_dice=full_dice(t, out),
                                     spike_rate=float(model.last_spike_rate) if variant == "snn" else float("nan")))
            print(f"{variant}:{gate} fold {fold}: final train loss {np.mean(losses):.4f} "
                  f"| {len(train_keys)} train / {len(test_keys)} held-out glands | {time.time() - t0:.0f}s", flush=True)
            with (a.out / "cv_results.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)

    report(rows, a.out)


def report(rows, out):
    lines = []
    say = lambda s="": (print(s), lines.append(s))
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    ref = [r for r in rows if r["arm"] == arms[0]]
    key = lambda r: (r["case"], r["side"])
    base = {key(r): r["baseline_dice"] for r in ref}
    rtrip = {key(r): r["roundtrip_dice"] for r in ref}
    routed = {key(r): r["routed"] for r in ref}
    keys = sorted(base)
    groups = [k[0] for k in keys]
    rk = [k for k in keys if routed[k]]
    rgroups = [k[0] for k in rk]
    rng = np.random.default_rng(SEED)
    b_all = np.array([base[k] for k in keys])
    b_rt = np.array([base[k] for k in rk])
    say(f"dev158 5-fold CV | glands {len(keys)} | routed {len(rk)}")
    say(f"tile round-trip check (nnU-Net probability through the same put-back path): "
        f"{np.mean([rtrip[k] for k in keys]):.4f} vs exact {b_all.mean():.4f}")
    say(f"\n{'arm':16s} {'all glands':>11s} {'delta [95% CI]':>27s} {'routed':>8s} {'delta [95% CI]':>27s} "
        f"{'policy bilateral':>17s} {'spike rate':>11s}")
    say(f"{'nnU-Net C2':16s} {b_all.mean():11.4f} {'':>27s} {b_rt.mean():8.4f} {'':>27s} "
        f"{np.mean([(base[(c, 'left')] + base[(c, 'right')]) / 2 for c in sorted(set(groups))]):17.4f}")
    refined = {}
    for arm in arms:
        rr = {key(r): r for r in rows if r["arm"] == arm}
        refined[arm] = rr
        d_all = np.array([rr[k]["refined_dice"] for k in keys]) - b_all
        d_rt = np.array([rr[k]["refined_dice"] for k in rk]) - b_rt
        ca, cr = boot_ci(d_all, groups, rng), boot_ci(d_rt, rgroups, rng)
        policy = {k: (rr[k]["refined_dice"] if routed[k] else base[k]) for k in keys}
        bil = np.mean([(policy[(c, 'left')] + policy[(c, 'right')]) / 2 for c in sorted(set(groups))])
        srs = [rr[k]["spike_rate"] for k in keys if np.isfinite(rr[k]["spike_rate"])]
        sr = float(np.mean(srs)) if srs else float("nan")
        say(f"{arm:16s} {b_all.mean() + d_all.mean():11.4f} {d_all.mean():+9.4f} [{ca[0]:+.4f}, {ca[1]:+.4f}] "
            f"{b_rt.mean() + d_rt.mean():8.4f} {d_rt.mean():+9.4f} [{cr[0]:+.4f}, {cr[1]:+.4f}] {bil:17.4f} "
            f"{sr:11.4f}")
    say("\npaired spiking - analog on ROUTED glands (same gate setting):")
    for gate in ("gate", "nogate"):
        s, an = f"snn:{gate}", f"analog:{gate}"
        if s in refined and an in refined:
            d = np.array([refined[s][k]["refined_dice"] - refined[an][k]["refined_dice"] for k in rk])
            ci = boot_ci(d, rgroups, rng)
            say(f"  {gate:7s}: {d.mean():+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] | snn better {int((d > 1e-9).sum())}, "
                f"worse {int((d < -1e-9).sum())}")
    (out / "cv_report.txt").write_text("\n".join(lines) + "\n")
    print(f"\nwrote {out}/cv_results.csv and {out}/cv_report.txt")


if __name__ == "__main__":
    main()
