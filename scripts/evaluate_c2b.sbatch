#!/bin/bash -l
#SBATCH --job-name=c2b_evaluation
#SBATCH --partition=k2-medpri
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=c2b_evaluation.%j.out
#SBATCH --error=c2b_evaluation.%j.err

# CPU-only audit of the existing Dataset702 C2b development validation.
# No training, inference, or external test evaluation.
set -Eeuo pipefail
ROOT="${ADRENAL_PROJECT_ROOT:-/mnt/userapps/isrcdl_apps/mfayemiwo/DaisyProject/adrenal_segmentation}"
cd "$ROOT"

module load amd-rocm/rocm-6.3.3
module load apps/python3/3.12.4/gcc-14.1.0
module load compilers/gcc/14.1.0
module load libs/gcc/14.1.0
source .venv/bin/activate

export nnUNet_raw="$ROOT/nnunet_raw"
export nnUNet_preprocessed="$ROOT/nnunet_preprocessed"
export nnUNet_results="$ROOT/nnunet_results"
export nnUNet_compile=F
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

F="$nnUNet_results/Dataset702_AMOSTotalSegAdrenalCT/nnUNetTrainer__nnUNetResEncUNetLPlans_sampleDice__3d_fullres/fold_0"
AUDIT="$ROOT/runs/tail_audit_dataset702.py"
SUMMARY="$F/validation/summary.json"
OUT="$ROOT/runs/c2b_dev158_tail_audit.csv"

echo "C2b development validation audit | $(date)"
echo "Git commit: $(git rev-parse HEAD) | SLURM job: ${SLURM_JOB_ID:-manual}"
echo "Python: $(command -v python)"
echo "Fold: $F"
if [[ -d "$F" ]]; then
    ls -lh "$F"
fi

[[ -s "$F/checkpoint_final.pth" ]] || {
    echo "STOP: C2b final checkpoint missing; inspect training logs before resubmission." >&2
    exit 2
}
[[ -s "$SUMMARY" ]] || { echo "STOP: validation summary missing: $SUMMARY" >&2; exit 2; }
[[ -s "$AUDIT" ]] || { echo "STOP: existing local audit script missing: $AUDIT" >&2; exit 2; }

# Validate the cohort count before computing the same tail audit used for C2.
python - "$SUMMARY" <<'PY'
import json
import sys
from pathlib import Path

data = json.loads(Path(sys.argv[1]).read_text())
cases = data.get("metric_per_case", [])
if len(cases) != 158:
    raise SystemExit(f"STOP: expected 158 validation cases, found {len(cases)}")
print(f"Validation cases: {len(cases)}", flush=True)
print("nnU-Net foreground aggregate:", data.get("foreground_mean"), flush=True)
print("Per-class aggregate:", data.get("mean"), flush=True)
PY

# Preserve prior audit output on repeat runs.
if [[ -e "$OUT" ]]; then
    OUT="$ROOT/runs/c2b_dev158_tail_audit.${SLURM_JOB_ID:-$(date +%s)}.csv"
fi
python -u "$AUDIT" "$SUMMARY" "$OUT"
[[ -s "$OUT" ]] || { echo "STOP: audit produced no CSV: $OUT" >&2; exit 2; }

echo "Evidence SHA256:"
sha256sum "$F/checkpoint_final.pth" "$SUMMARY" "$AUDIT" "$OUT"
echo "SUCCESS: C2b evaluation completed. CSV: $OUT"
