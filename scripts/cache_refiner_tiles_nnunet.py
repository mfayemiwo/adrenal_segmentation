#!/usr/bin/env python3
"""Cut one refinement tile per adrenal gland from nnU-Net probabilities.

Input per case: the CT, nnU-Net's saved probabilities (.npz) and segmentation
(.nii.gz) from `nnUNetv2_predict --save_probabilities`, and the reference label.

The tile centre is chosen from the PREDICTED probability of that gland only
(smoothed argmax), never from the label. The label is cropped with the same
box so the refiner can be trained and scored, and so we can report how often
the box actually contains the gland.

Each tile is resampled to a fixed physical grid (default 48^3 voxels of 1.5 mm
= 72 mm cube) and stored with the S-I axis first, which is the order the
AdrenaSpike3D refiner integrates over. Everything needed to put a refined tile
back into the full volume and score it exactly on the ORIGINAL grid is stored
alongside (crop box, label/prediction inside the box, counts outside the box).

Routing: a gland is marked `routed` when nnU-Net's predicted volume is below
--route-mm3 (default 2500 mm3, chosen on dev158: catches all 48 truly small
glands while routing 87/316). Routing uses the prediction only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

HU_LO, HU_HI = -200.0, 300.0


def load_probabilities(npz: Path, seg: np.ndarray) -> np.ndarray:
    raw = np.load(npz)["probabilities"].astype(np.float32)
    for cand in (raw.transpose(0, 3, 2, 1), raw):       # SimpleITK (c,z,y,x) -> nibabel (c,x,y,z)
        if cand.shape[1:] == seg.shape and (np.argmax(cand, 0) == seg).mean() >= 0.999:
            return cand
    raise SystemExit(f"{npz.name}: probabilities do not reproduce the nnU-Net segmentation")


def box_slices(center, half, shape):
    src, dst = [], []
    for c, h, n in zip(center, half, shape):
        lo, hi = c - h, c + h
        s0, s1 = max(lo, 0), min(hi, n)
        src.append(slice(s0, s1))
        dst.append(slice(s0 - lo, s0 - lo + (s1 - s0)))
    return tuple(src), tuple(dst)


def crop(vol, src, dst, size, fill):
    out = np.full(size, fill, dtype=vol.dtype)
    out[dst] = vol[src]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, required=True, help="folder of <case>_0000.nii.gz")
    ap.add_argument("--labels", type=Path, required=True, help="folder of <case>.nii.gz (1 left, 2 right)")
    ap.add_argument("--probs", type=Path, required=True, help="nnU-Net output folder with .npz + .nii.gz")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tile-mm", type=float, default=72.0)
    ap.add_argument("--spacing", type=float, default=1.5)
    ap.add_argument("--route-mm3", type=float, default=2500.0)
    ap.add_argument("--out-of-fold", action="store_true",
                    help="assert that the backbone never trained on these cases (true for dev158 with C2)")
    a = ap.parse_args()

    tile = int(round(a.tile_mm / a.spacing))
    a.out.mkdir(parents=True, exist_ok=True)
    cases = sorted(p.name[:-7] for p in a.labels.glob("*.nii.gz"))
    if not cases:
        raise SystemExit(f"no labels in {a.labels}")
    rows = []
    for i, cid in enumerate(cases, 1):
        img = nib.load(str(a.images / f"{cid}_0000.nii.gz"))
        ct = np.asarray(img.dataobj, dtype=np.float32)
        lab = np.asarray(nib.load(str(a.labels / f"{cid}.nii.gz")).dataobj).astype(np.uint8)
        seg = np.asarray(nib.load(str(a.probs / f"{cid}.nii.gz")).dataobj).astype(np.uint8)
        if not (ct.shape == lab.shape == seg.shape):
            raise SystemExit(f"{cid}: CT/label/prediction shapes differ")
        prob = load_probabilities(a.probs / f"{cid}.npz", seg)
        A = img.affine
        spacing = np.sqrt((A[:3, :3] ** 2).sum(0))
        vox_mm3 = float(abs(np.linalg.det(A[:3, :3])))
        si = int(np.argmax(np.abs(A[2, :3])))
        perm = (si,) + tuple(ax for ax in range(3) if ax != si)    # S-I axis first
        half = [int(round(a.tile_mm / 2 / s)) for s in spacing]
        size = tuple(2 * h for h in half)
        ctn = (np.clip(ct, HU_LO, HU_HI) - (HU_LO + HU_HI) / 2) / ((HU_HI - HU_LO) / 2)
        for side, c in (("left", 1), ("right", 2)):
            p = prob[c]
            smooth = ndimage.gaussian_filter(p, sigma=[4.5 / s for s in spacing])
            center = [int(v) for v in np.unravel_index(int(np.argmax(smooth)), p.shape)]
            src, dst = box_slices(center, half, p.shape)
            ref_full, pred_full = lab == c, seg == c
            ref_box = crop(ref_full.astype(np.uint8), src, dst, size, 0)
            pred_box = crop(pred_full.astype(np.uint8), src, dst, size, 0)
            zoom = [tile / n for n in size]
            t_ct = ndimage.zoom(crop(ctn, src, dst, size, -1.0), zoom, order=1)
            t_p = ndimage.zoom(crop(p, src, dst, size, 0.0), zoom, order=1).clip(0, 1)
            t_m = ndimage.zoom(ref_box, zoom, order=0)
            n_ref, n_pred = int(ref_full.sum()), int(pred_full.sum())
            tp = int(np.logical_and(ref_full, pred_full).sum())
            tp_box = int(np.logical_and(ref_box, pred_box).sum())
            base = 2 * tp / (n_ref + n_pred) if n_ref + n_pred else 1.0
            pred_mm3 = n_pred * vox_mm3
            row = dict(case=cid, side=side, baseline_dice=base, pred_mm3=pred_mm3,
                       ref_mm3=n_ref * vox_mm3, routed=bool(pred_mm3 < a.route_mm3),
                       roi_ref_fraction=(ref_box.sum() / n_ref) if n_ref else float("nan"),
                       max_prob=float(p.max()))
            np.savez_compressed(
                a.out / f"{cid}_g{c}.npz",
                ct=t_ct.transpose(perm).astype(np.float16), prob=t_p.transpose(perm).astype(np.float16),
                mask=t_m.transpose(perm).astype(np.uint8),
                ref_box=ref_box, pred_box=pred_box, perm=np.array(perm), box_size=np.array(size),
                ref_out=n_ref - int(ref_box.sum()), pred_out=n_pred - int(pred_box.sum()),
                tp_out=tp - tp_box, baseline_dice=base, pred_mm3=pred_mm3, routed=row["routed"])
            rows.append(row)
        if i % 20 == 0:
            print(f"  {i}/{len(cases)}", flush=True)

    routed = [r for r in rows if r["routed"]]
    frac = np.array([r["roi_ref_fraction"] for r in rows if np.isfinite(r["roi_ref_fraction"])])
    manifest = dict(cases=len(cases), tiles=len(rows), tile_voxels=tile, tile_mm=a.tile_mm,
                    spacing_mm=a.spacing, route_mm3=a.route_mm3, routed=len(routed),
                    operating_threshold=0.5, out_of_fold_training_probabilities=bool(a.out_of_fold),
                    hu_window=[HU_LO, HU_HI], source_probs=str(a.probs), glands=rows)
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"\n{len(rows)} gland tiles from {len(cases)} cases | routed (pred < {a.route_mm3:.0f} mm3): {len(routed)}")
    print(f"baseline gland Dice: all {np.mean([r['baseline_dice'] for r in rows]):.4f} | "
          f"routed {np.mean([r['baseline_dice'] for r in routed]):.4f}")
    print(f"reference gland inside its tile: median {np.median(frac):.3f}, "
          f"fully inside (>=0.99) {int((frac >= 0.99).sum())}/{len(frac)}, "
          f"mostly missed (<0.5) {int((frac < 0.5).sum())}")
    print(f"wrote {a.out}/manifest.json")


if __name__ == "__main__":
    main()
