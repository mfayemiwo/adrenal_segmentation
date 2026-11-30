#!/bin/bash -l
#SBATCH --job-name=refiner_cv_dev158
#SBATCH --partition=k2-gpu-amd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:mi300x:1
#SBATCH --output=refiner_cv_dev158.%j.out
#SBATCH --error=refiner_cv_dev158.%j.err

# C3 (analog) vs C4 (spiking) AdrenaSpike3D refiner on top of the frozen C2
# backbone, 5-fold patient cross-validation on the 158 development cases only.
# C2 never trained on these cases, so its probabilities here are out-of-fold.
# Neither test cohort (AMOS 100, TotalSegmentator 76) is touched.
#
# Inputs come from scripts/predict_c0_c2_ensemble.sbatch (already run):
#   runs/c0_c2_ensemble/dev158_inputs/{imagesTs,labelsTs}, runs/c0_c2_ensemble/dev158_C2
# Output: runs/refiner_cv_dev158/cv/cv_report.txt
set -Eeuo pipefail
ROOT="${ADRENAL_PROJECT_ROOT:-/mnt/userapps/isrcdl_apps/mfayemiwo/DaisyProject/adrenal_segmentation}"
cd "$ROOT"
module load amd-rocm/rocm-6.3.3 apps/python3/3.12.4/gcc-14.1.0 compilers/gcc/14.1.0 libs/gcc/14.1.0
source .venv/bin/activate
CACHE_BASE="$ROOT/.hpc_cache/nnunet"
export MIOPEN_USER_DB_PATH="$CACHE_BASE/miopen_db" MIOPEN_CUSTOM_CACHE_DIR="$CACHE_BASE/miopen_cache"
export XDG_CACHE_HOME="$CACHE_BASE/xdg" TORCH_HOME="$CACHE_BASE/torch"
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR" "$XDG_CACHE_HOME" "$TORCH_HOME"

SRC="$ROOT/runs/c0_c2_ensemble"
OUT="$ROOT/runs/refiner_cv_dev158"
echo "Git commit: $(git rev-parse HEAD) | SLURM job: ${SLURM_JOB_ID:-manual}"
python -c "import torch, snntorch, scipy, nibabel; assert torch.cuda.is_available(); print('torch', torch.__version__, '| snntorch', snntorch.__version__, '| GPU', torch.cuda.get_device_name(0))"
n=$(ls "$SRC/dev158_C2"/*.npz | wc -l)
[[ "$n" -eq 158 ]] || { echo "STOP: expected 158 C2 probability files in $SRC/dev158_C2, found $n" >&2; exit 2; }

if [[ ! -s "$OUT/tiles/manifest.json" ]]; then
  python -u scripts/cache_refiner_tiles_nnunet.py \
    --images "$SRC/dev158_inputs/imagesTs" --labels "$SRC/dev158_inputs/labelsTs" \
    --probs "$SRC/dev158_C2" --out "$OUT/tiles" --route-mm3 2500 --out-of-fold
fi

python -u scripts/cv_refiner_dev158.py --tiles "$OUT/tiles" --out "$OUT/cv" \
  --arms analog:gate,snn:gate,analog:nogate,snn:nogate --folds 5 --epochs 40

echo "SUCCESS: report at $OUT/cv/cv_report.txt"
