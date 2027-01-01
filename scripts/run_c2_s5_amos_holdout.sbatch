#!/bin/bash -l
#SBATCH --job-name=c2_s5_amos_holdout
#SBATCH --partition=k2-gpu-amd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:mi300x:1
#SBATCH --array=0-7%2
#SBATCH --output=c2_s5_amos_holdout.%A_%a.out
#SBATCH --error=c2_s5_amos_holdout.%A_%a.err

set -Eeuo pipefail
umask 077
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
OUT="$ROOT/runs/c2_s5_amos_holdout/${SLURM_ARRAY_JOB_ID:?submit via wrapper}"
export S5_GIT_COMMIT="${S5_GIT_COMMIT:?submit via scripts/submit_c2_s5_amos_holdout.sh}"
[[ "$(git rev-parse HEAD)" == "$S5_GIT_COMMIT" ]] || { echo "Git HEAD changed after submission" >&2; exit 2; }
echo "S5 AMOS holdout | Git $S5_GIT_COMMIT | array $SLURM_ARRAY_JOB_ID shard $SLURM_ARRAY_TASK_ID"
printf "%s  %s\n" \
  0c9b3008789923d7abb74e7fff90d0cd94cc45be875a07c06bc6b8c6139f93ac "$MODEL/fold_0/checkpoint_final.pth" \
  da5a95ee5f05445a79897e68a77f08a2051e75f397d187145be1a35b08119219 "$PRE/splits_final.json" | sha256sum -c -
S3="${S3_RUN_DIR:-$ROOT/runs/c2_s3_qat_recovery/11364167}"
test -f "$S3/manifest.json" && test -f "$S3/summary.json" && test -f "$S3/decoder_final.pt"
python -u scripts/c2_s5_amos_holdout.py evaluate --model "$MODEL" --pre "$PRE" --s3 "$S3" --s4 "$ROOT/runs/c2_s4_full_volume/11432895" --plan "$ROOT/runs/expanded_dataset702/plan.json" --out "$OUT" --shard "$SLURM_ARRAY_TASK_ID"
