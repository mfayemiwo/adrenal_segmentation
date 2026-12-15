#!/bin/bash -l
#SBATCH --job-name=c2_backbone_audit
#SBATCH --partition=k2-medpri
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=c2_backbone_audit.%j.out
#SBATCH --error=c2_backbone_audit.%j.err

# S0: read-only inspection of the frozen C2 model before selective spiking conversion.
# No training, GPU allocation, external data access, or model/prediction modification.
set -Eeuo pipefail
ROOT="${ADRENAL_PROJECT_ROOT:-/mnt/userapps/isrcdl_apps/mfayemiwo/DaisyProject/adrenal_segmentation}"
cd "$ROOT"
module load amd-rocm/rocm-6.3.3 apps/python3/3.12.4/gcc-14.1.0 compilers/gcc/14.1.0 libs/gcc/14.1.0
source .venv/bin/activate
export nnUNet_raw="$ROOT/nnunet_raw"
export nnUNet_preprocessed="$ROOT/nnunet_preprocessed"
export nnUNet_results="$ROOT/nnunet_results"
export nnUNet_compile=F
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
MODEL="$nnUNet_results/Dataset702_AMOSTotalSegAdrenalCT/nnUNetTrainer__nnUNetPlans__3d_fullres"
SPLIT="$nnUNet_preprocessed/Dataset702_AMOSTotalSegAdrenalCT/splits_final.json"
OUT="$ROOT/runs/c2_backbone_audit/${SLURM_JOB_ID:-$(date +%s)}"
mkdir -p "$OUT"
echo "C2 backbone audit | $(date) | Git $(git rev-parse HEAD)"
for f in "$MODEL/plans.json" "$MODEL/dataset.json" "$MODEL/fold_0/checkpoint_final.pth" "$MODEL/fold_0/validation/summary.json" "$SPLIT"; do
    [[ -s "$f" ]] || { echo "STOP: required file missing: $f" >&2; exit 2; }
done
sha256sum "$MODEL/fold_0/checkpoint_final.pth" "$MODEL/plans.json" "$MODEL/dataset.json" "$MODEL/fold_0/validation/summary.json" "$SPLIT" | tee "$OUT/evidence.sha256"

python - "$MODEL" "$SPLIT" "$OUT" <<'PY'
import collections
import importlib.metadata as md
import json
import math
import statistics
import sys
from pathlib import Path
import torch
from torch import nn
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

model_dir, split_path, out = map(Path, sys.argv[1:])
torch.set_num_threads(1)
plans = json.loads((model_dir / "plans.json").read_text())
dataset = json.loads((model_dir / "dataset.json").read_text())
split = json.loads(split_path.read_text())[0]
train, val = set(split["train"]), set(split["val"])
assert len(split["train"]) == len(train) == 1095
assert len(split["val"]) == len(val) == 158 and not train & val
assert all(x.startswith("tsv3_") for x in val), "unexpected validation source"
summary = json.loads((model_dir / "fold_0/validation/summary.json").read_text())
cases = summary["metric_per_case"]
assert len(cases) == 158

def case_id(row):
    name = Path(row["reference_file"]).name
    return name.removesuffix(".nii.gz").removesuffix(".nii")

ids = [case_id(row) for row in cases]
assert len(set(ids)) == 158 and set(ids) == val, "summary does not match frozen validation IDs"

def scores(label):
    return [float(r["metrics"][str(label)]["Dice"]) for r in cases]

left, right = scores(1), scores(2)
assert all(math.isfinite(v) and 0 <= v <= 1 for v in left + right)
bilateral = [(a+b)/2 for a,b in zip(left,right)]
metrics = {
    "n_cases": len(cases), "left_mean": statistics.mean(left),
    "right_mean": statistics.mean(right), "patient_bilateral_mean": statistics.mean(bilateral),
    "patient_bilateral_median": statistics.median(bilateral),
    "left_zero": sum(x == 0 for x in left), "right_zero": sum(x == 0 for x in right),
    "nnunet_foreground_mean": summary.get("foreground_mean"),
}
print("PASS: frozen validation IDs and 1095/158 split verified")
print("C2 metrics:", json.dumps(metrics, indent=2))

versions = {"torch": torch.__version__, "hip": torch.version.hip}
for package in ("nnunetv2", "dynamic-network-architectures", "snntorch", "numpy"):
    try:
        versions[package] = md.version(package)
    except md.PackageNotFoundError:
        versions[package] = None
print("Versions:", json.dumps(versions, indent=2))
print("Labels:", dataset.get("labels"))
print("Plans 3d_fullres:", json.dumps(plans["configurations"]["3d_fullres"], indent=2))

# Use nnU-Net's own inference network builder, rather than guessing class names.
# This reads the trusted locally trained checkpoint; no forward or inference is run.
predictor = nnUNetPredictor(device=torch.device("cpu"), perform_everything_on_device=False,
                            verbose=False, allow_tqdm=False)
predictor.initialize_from_trained_model_folder(str(model_dir), use_folds=(0,),
                                               checkpoint_name="checkpoint_final.pth")
net = predictor.network.cpu().eval()
# The predictor stores the fold parameters separately; explicitly load and check them.
net.load_state_dict(predictor.list_of_parameters[0], strict=True)
print("Network class:", type(net).__module__ + "." + type(net).__name__)
print("Total parameters:", sum(p.numel() for p in net.parameters()))
print("Module histogram:", dict(collections.Counter(type(m).__name__ for m in net.modules())))

modules = []
for name, mod in net.named_modules():
    row = {"name": name, "type": type(mod).__name__,
           "own_parameters": sum(p.numel() for p in mod.parameters(recurse=False))}
    if isinstance(mod, (nn.Conv3d, nn.ConvTranspose3d)):
        row.update(in_channels=mod.in_channels, out_channels=mod.out_channels,
                   kernel_size=mod.kernel_size, stride=mod.stride,
                   padding=mod.padding, groups=mod.groups)
    if isinstance(mod, nn.LeakyReLU):
        row["negative_slope"] = mod.negative_slope
    if isinstance(mod, (nn.InstanceNorm3d, nn.BatchNorm3d, nn.GroupNorm)):
        row.update(eps=mod.eps, affine=mod.affine)
    modules.append(row)

stages = []
for section in ("encoder", "decoder"):
    part = getattr(net, section, None)
    if part is None:
        print(f"WARNING: no {section} attribute")
        continue
    print(f"{section}: {type(part).__name__} | {sum(p.numel() for p in part.parameters())} parameters")
    blocks = getattr(part, "stages", None)
    if blocks is not None:
        for i, block in enumerate(blocks):
            path = f"{section}.stages.{i}"
            pcount = sum(p.numel() for p in block.parameters())
            acts = [{"path": r["name"], "type": r["type"],
                     **({"negative_slope": r["negative_slope"]} if "negative_slope" in r else {})}
                    for r in modules if r["name"].startswith(path+".")
                    and r["type"] in ("ReLU","LeakyReLU","PReLU","GELU","SiLU","ELU")]
            row = {"path": path, "parameters": pcount, "activations": acts}
            stages.append(row)
            print(json.dumps(row))

report = {"versions": versions, "metrics": metrics, "labels": dataset.get("labels"),
          "configuration": plans["configurations"]["3d_fullres"],
          "network_class": type(net).__module__ + "." + type(net).__name__,
          "parameters": sum(p.numel() for p in net.parameters()),
          "stages": stages, "modules": modules}
(out / "architecture.json").write_text(json.dumps(report, indent=2) + "\n")
(out / "network.txt").write_text(str(net) + "\n")
print("SUCCESS: C2 checkpoint loaded strictly; architecture audit saved to", out)
PY
