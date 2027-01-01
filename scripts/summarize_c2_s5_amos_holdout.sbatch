#!/bin/bash -l
#SBATCH --job-name=c2_s5_summary
#SBATCH --partition=k2-medpri
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=c2_s5_summary.%j.out
#SBATCH --error=c2_s5_summary.%j.err

set -Eeuo pipefail
umask 077
ROOT="${ADRENAL_PROJECT_ROOT:-/mnt/userapps/isrcdl_apps/mfayemiwo/DaisyProject/adrenal_segmentation}"
cd "$ROOT"
module load amd-rocm/rocm-6.3.3 apps/python3/3.12.4/gcc-14.1.0 compilers/gcc/14.1.0 libs/gcc/14.1.0
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
[[ "$(git rev-parse HEAD)" == "${S5_GIT_COMMIT:?submit via wrapper}" ]] || { echo "Git HEAD changed after submission" >&2; exit 2; }
MODEL="$ROOT/nnunet_results/Dataset702_AMOSTotalSegAdrenalCT/nnUNetTrainer__nnUNetPlans__3d_fullres"
PRE="$ROOT/nnunet_preprocessed/Dataset702_AMOSTotalSegAdrenalCT"
S3="${S3_RUN_DIR:-$ROOT/runs/c2_s3_qat_recovery/11364167}"
OUT="$ROOT/runs/c2_s5_amos_holdout/${S5_ARRAY_JOB_ID:?missing array job ID}"
python -u scripts/c2_s5_amos_holdout.py summarize --model "$MODEL" --pre "$PRE" --s3 "$S3" --s4 "$ROOT/runs/c2_s4_full_volume/11432895" --plan "$ROOT/runs/expanded_dataset702/plan.json" --out "$OUT"
