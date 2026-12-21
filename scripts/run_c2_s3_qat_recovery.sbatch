#!/bin/bash -l
#SBATCH --job-name=c2_s3_qat_recovery
#SBATCH --partition=k2-gpu-amd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:mi300x:1
#SBATCH --output=c2_s3_qat_recovery.%j.out
#SBATCH --error=c2_s3_qat_recovery.%j.err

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
CACHE_BASE="$ROOT/.hpc_cache/nnunet"
export TRITON_HOME="$CACHE_BASE" TRITON_CACHE_DIR="$CACHE_BASE/triton"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_BASE/torchinductor" XDG_CACHE_HOME="$CACHE_BASE/xdg"
export TORCH_HOME="$CACHE_BASE/torch" TORCH_EXTENSIONS_DIR="$CACHE_BASE/torch_extensions"
export MIOPEN_USER_DB_PATH="$CACHE_BASE/miopen_db" MIOPEN_CUSTOM_CACHE_DIR="$CACHE_BASE/miopen_cache"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$TORCH_EXTENSIONS_DIR" "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR"
MODEL="$nnUNet_results/Dataset702_AMOSTotalSegAdrenalCT/nnUNetTrainer__nnUNetPlans__3d_fullres"
PRE="$nnUNet_preprocessed/Dataset702_AMOSTotalSegAdrenalCT"
OUT="$ROOT/runs/c2_s3_qat_recovery/${SLURM_JOB_ID:-$(date +%s)}"
echo "S3 QAT recovery | Git $(git rev-parse HEAD) | SLURM ${SLURM_JOB_ID:-manual}"
printf "%s  %s\n" \
  0c9b3008789923d7abb74e7fff90d0cd94cc45be875a07c06bc6b8c6139f93ac "$MODEL/fold_0/checkpoint_final.pth" \
  da5a95ee5f05445a79897e68a77f08a2051e75f397d187145be1a35b08119219 "$PRE/splits_final.json" | sha256sum -c -
S2="${S2_RUN_DIR:-$ROOT/runs/c2_s2_layer_screen/11357321}"
test -f "$S2/manifest.json" && test -f "$S2/summary.json"
python -u scripts/c2_s3_qat_recovery.py --model "$MODEL" --preprocessed "$PRE" --s2 "$S2" --out "$OUT"
