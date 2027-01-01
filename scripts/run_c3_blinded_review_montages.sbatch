#!/bin/bash -l
#SBATCH --job-name=c3_blinded_review
#SBATCH --partition=k2-medpri
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=c3_blinded_review.%j.out
#SBATCH --error=c3_blinded_review.%j.err
set -Eeuo pipefail
umask 077
ROOT="${ADRENAL_PROJECT_ROOT:-/mnt/userapps/isrcdl_apps/mfayemiwo/DaisyProject/adrenal_segmentation}"
cd "$ROOT"
module load amd-rocm/rocm-6.3.3 apps/python3/3.12.4/gcc-14.1.0 compilers/gcc/14.1.0 libs/gcc/14.1.0
source .venv/bin/activate
AUDIT="runs/c3_failure_audit/${C3_FAILURE_JOB_ID:?set C3_FAILURE_JOB_ID to a completed audit job}"
[[ -s "$AUDIT/summary.json" && -s "$AUDIT/review_plan_private.csv" ]]
python -u scripts/render_totalseg_v3_adrenal_qc.py --plan "$AUDIT/review_plan_private.csv" \
   --out-dir "$AUDIT/review_montages_private" --resume
echo "SUCCESS: reference-only montage preparation; expert review is still required."
