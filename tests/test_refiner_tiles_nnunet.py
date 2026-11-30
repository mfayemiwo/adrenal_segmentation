"""Refiner tiles: probability-only placement and exact put-back scoring."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

nib = pytest.importorskip("nibabel")
ROOT = Path(__file__).resolve().parent.parent


def _case(tmp, cid, small):
    A = np.diag([1.5, 1.5, 1.5, 1.0])
    shape = (80, 70, 60)
    lab = np.zeros(shape, np.uint8)
    lab[50:54 if small else 60, 30:34 if small else 42, 25:31 if small else 39] = 1
    lab[15:23, 30:40, 25:39] = 2
    p1 = np.where(lab == 1, 0.35 if small else 0.9, 0.01)
    p2 = np.where(lab == 2, 0.9, 0.01)
    prob = np.stack([np.clip(1 - p1 - p2, 1e-3, 1), p1, p2]).astype(np.float32)
    prob /= prob.sum(0, keepdims=True)
    seg = np.argmax(prob, 0).astype(np.uint8)
    for d in ("img", "lab", "pred"):
        (tmp / d).mkdir(exist_ok=True)
    nib.save(nib.Nifti1Image(np.where(lab > 0, 40.0, -50.0).astype(np.float32), A), str(tmp / "img" / f"{cid}_0000.nii.gz"))
    nib.save(nib.Nifti1Image(lab, A), str(tmp / "lab" / f"{cid}.nii.gz"))
    nib.save(nib.Nifti1Image(seg, A), str(tmp / "pred" / f"{cid}.nii.gz"))
    np.savez_compressed(tmp / "pred" / f"{cid}.npz", probabilities=prob.transpose(0, 3, 2, 1))


def test_tiles_roundtrip_reproduces_nnunet_dice(tmp_path):
    _case(tmp_path, "tsv3_a", small=False)
    _case(tmp_path, "tsv3_b", small=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "cache_refiner_tiles_nnunet.py"),
                    "--images", str(tmp_path / "img"), "--labels", str(tmp_path / "lab"),
                    "--probs", str(tmp_path / "pred"), "--out", str(tmp_path / "tiles"), "--out-of-fold"],
                   check=True)
    sys.path.insert(0, str(ROOT / "scripts"))
    pytest.importorskip("torch")
    pytest.importorskip("snntorch")
    from cv_refiner_dev158 import full_dice
    for f in sorted((tmp_path / "tiles").glob("*.npz")):
        t = dict(np.load(f))
        assert t["ct"].shape == (48, 48, 48)
        assert abs(full_dice(t, t["prob"].astype(np.float32)) - float(t["baseline_dice"])) < 1e-6
        if f.stem == "tsv3_b_g1":                      # confidently missed small gland
            assert bool(t["routed"]) and float(t["baseline_dice"]) == 0.0
            assert t["mask"].sum() > 0                 # but the tile still contains it
            assert full_dice(t, t["mask"].astype(np.float32)) == 1.0
