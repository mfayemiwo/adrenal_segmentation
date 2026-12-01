#!/bin/bash -l
#SBATCH --job-name=unet_refiner_cv
#SBATCH --partition=k2-gpu-amd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:mi300x:1
#SBATCH --output=unet_refiner_cv.%j.out
#SBATCH --error=unet_refiner_cv.%j.err

# Decisive strong-analog refiner test on dev158 (development data only).
# Reuses the tiles built by run_refiner_cv_dev158.sbatch; same folds and report.
set -Eeuo pipefail
ROOT="${ADRENAL_PROJECT_ROOT:-/mnt/userapps/isrcdl_apps/mfayemiwo/DaisyProject/adrenal_segmentation}"
cd "$ROOT"
module load amd-rocm/rocm-6.3.3 apps/python3/3.12.4/gcc-14.1.0 compilers/gcc/14.1.0 libs/gcc/14.1.0
source .venv/bin/activate
CACHE_BASE="$ROOT/.hpc_cache/nnunet"
export MIOPEN_USER_DB_PATH="$CACHE_BASE/miopen_db" MIOPEN_CUSTOM_CACHE_DIR="$CACHE_BASE/miopen_cache"
export XDG_CACHE_HOME="$CACHE_BASE/xdg" TORCH_HOME="$CACHE_BASE/torch"
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR" "$XDG_CACHE_HOME" "$TORCH_HOME"
TILES="$ROOT/runs/refiner_cv_dev158/tiles"
[[ -s "$TILES/manifest.json" ]] || { echo "STOP: run scripts/run_refiner_cv_dev158.sbatch first (builds the tiles)" >&2; exit 2; }
echo "Git commit: $(git rev-parse HEAD) | SLURM job: ${SLURM_JOB_ID:-manual}"
python -c "import torch, snntorch; assert torch.cuda.is_available(); print('GPU', torch.cuda.get_device_name(0))"
python -u scripts/cv_unet_refiner_dev158.py --tiles "$TILES" --out "$ROOT/runs/refiner_cv_dev158/unet" \
  --arms unet:uniform,unet:oversampled --folds 5 --iterations 4000 --batch-size 8
echo "SUCCESS: report at $ROOT/runs/refiner_cv_dev158/unet/cv_report.txt"
