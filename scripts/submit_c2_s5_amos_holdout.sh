#!/bin/bash
set -Eeuo pipefail
ROOT="${ADRENAL_PROJECT_ROOT:-/mnt/userapps/isrcdl_apps/mfayemiwo/DaisyProject/adrenal_segmentation}"
cd "$ROOT"
S3="${S3_RUN_DIR:-$ROOT/runs/c2_s3_qat_recovery/11364167}"
for f in manifest.json summary.json decoder_final.pt; do
    test -s "$S3/$f" || { echo "Missing S3 artifact: $S3/$f" >&2; exit 2; }
done
git diff --quiet HEAD -- scripts/c2_s4_full_volume.py scripts/c2_s5_amos_holdout.py scripts/run_c2_s5_amos_holdout.sbatch scripts/summarize_c2_s5_amos_holdout.sbatch scripts/c2_s3_qat_recovery.py scripts/c2_s2_layer_screen.py scripts/c2_spiking_bottleneck_pilot.py || { echo "Commit or revert local changes to the S5 scripts first." >&2; exit 2; }
test -s "$ROOT/runs/c2_s4_full_volume/11432895/summary.json"
test -s "$ROOT/runs/expanded_dataset702/plan.json"
COMMIT="$(git rev-parse HEAD)"
GPU="$(sbatch --parsable --export=ALL,S5_GIT_COMMIT="$COMMIT" scripts/run_c2_s5_amos_holdout.sbatch)"
GPU="${GPU%%;*}"
[[ "$GPU" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch response: $GPU" >&2; exit 2; }
AGG="$(sbatch --parsable --dependency=afterok:"$GPU" --export=ALL,S5_ARRAY_JOB_ID="$GPU",S5_GIT_COMMIT="$COMMIT" scripts/summarize_c2_s5_amos_holdout.sbatch)"
AGG="${AGG%%;*}"
echo "S5 GPU array job: $GPU (8 shards, at most 2 active)"
echo "S5 CPU summary job: $AGG (waits for all GPU shards)"
echo "Results: runs/c2_s5_amos_holdout/$GPU/summary.json"
echo "After jobs finish: cat c2_s5_summary.$AGG.out"
