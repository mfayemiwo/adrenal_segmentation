#!/bin/bash -l
#SBATCH --job-name=c3_failure_audit
#SBATCH --partition=k2-medpri
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=c3_failure_audit.%j.out
#SBATCH --error=c3_failure_audit.%j.err
set -Eeuo pipefail
umask 077
ROOT="${ADRENAL_PROJECT_ROOT:-/mnt/userapps/isrcdl_apps/mfayemiwo/DaisyProject/adrenal_segmentation}"
cd "$ROOT"
module load amd-rocm/rocm-6.3.3 apps/python3/3.12.4/gcc-14.1.0 compilers/gcc/14.1.0 libs/gcc/14.1.0
source .venv/bin/activate
echo "Git $(git rev-parse HEAD) | SLURM $SLURM_JOB_ID"
python -u scripts/audit_c3_failure_modes.py \
  --pre nnunet_preprocessed/Dataset702_AMOSTotalSegAdrenalCT \
  --plan runs/expanded_dataset702/plan.json \
  --s4 runs/c2_s4_full_volume/11432895 \
  --out "runs/c3_failure_audit/$SLURM_JOB_ID"
