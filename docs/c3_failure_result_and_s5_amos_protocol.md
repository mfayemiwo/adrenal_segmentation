# C3 failure audit result and frozen S5 AMOS holdout protocol

## C3 failure audit completed (investigator-reported result)

SLURM **11450588**, Git 4ba27dcb3b04d930fcb8106ea3af3b0d7ff95d41.
Success on frozen 158 development patients, parent S4 array 11432895.
S4 summary SHA256 0c1cc5b2e688f4d790b8c5ef386f7a8a6f2f8cd47c489e83398a19bb3b5fbca2;
split da5a95ee5f05445a79897e68a77f08a2051e75f397d187145be1a35b08119219;
metadata b9ca9a5ce9407f9caad1d039c7574cba154efe93f3a5802bc1aed2e05a732922.
Original summary and private case files at `runs/c3_failure_audit/11450588/`.
No direct cluster inspection; result supplied by investigator.

| Original acquisition thickness | TS train n | Dev n (small patients) | C2 dev Dice | QAT spike dev Dice |
|---|---:|---:|---:|---:|
| <=1.25 mm | 155 | 23 (6) | .7493050832 | .7470478298 |
| >1.25 to 2.5 mm | 369 | 69 (12) | .8779571305 | .8738526523 |
| >2.5 mm | 202 | 43 (9) | .8551092883 | .8526537317 |
| Unknown | 169 | 23 (5) | .8759593182 | .8730374568 |

C2 small-patient subgroup mean by same thickness order .4146104298,
.7024834909, .6603807886, .8014756982; corresponding QAT spike .4042437808,
.6956322094, .6570262164, .7955541897. Non-small-patient C2 .8674326080,
.9148989494, .9066550676, .8966492127 and QAT spike .8680374942,
.9113727455, .9044374857, .8945605866. These are associations in small,
different subgroups with missing metadata; source acquisition thickness
does not equal distributed resolution and causality cannot be claimed.

| Model/volume band (mm3) | n glands | Precision (nonempty) | Recall | Median predicted/reference volume | Mean FP/ref | Mean FN/ref | Dice <.75 |
|---|---:|---:|---:|---:|---:|---:|---:|
| C2 <1500 | 48 | .646914 (45 defined) | .653864 | 1.029510 | .848077 | .346136 | 35 |
| C2 1500–<3000 | 70 | .850180 | .891165 | 1.060030 | .170275 | .108835 | 8 |
| C2 >=3000 | 198 | .913019 | .915667 | 1.005787 | .089541 | .084333 | 3 |
| Spike <1500 | 48 | .640241 (45 defined) | .649793 | 1.047834 | 1.089729 | .350207 | 36 |
| Spike 1500–<3000 | 70 | .845049 | .889426 | 1.076190 | .173089 | .110574 | 8 |
| Spike >=3000 | 198 | .913305 | .910770 | .999448 | .088387 | .089230 | 3 |

For C2 35 small glands Dice <.75: FP-dominant 12, FN-dominant 10,
mixed 9, nonempty no overlap 1, empty 3. Spike 36: same categories/counts
except mixed 10. Medium C2/spike: FN 2, FP 2, mixed 4 each; larger C2/spike:
mixed 2 and FN 1 each. Categories use preregistered FP>2*FN / FN>2*FP
rules after prioritizing empty and nonoverlap. FP/FN measured against
distributed reference, not clinical truth. Median volume ratio near one
coexists with substantial errors; no evidence for universal dilation,
erosion or confidence threshold as a solution. Glands within patients
correlated; no independent gland tests. May reflect localisation, contour
errors and/or annotations; no adjudication yet.

64-case reference-size-stratified QC plan created, **UNREVIEWED**:
32 small-patient and 32 random controls (seed 20270101). If qualified
reviewer available, optional source-only montages:

```bash
sbatch --export=ALL,C3_FAILURE_JOB_ID=11450588 scripts/run_c3_blinded_review_montages.sbatch
```

Keep images and review keys private. Do not infer inaccurate labels from
model disagreement or drop cases. Do not run more unfocused audits,
refiners, architecture or loss sweeps; defer 1 mm training. Reconsider a
targeted accuracy method only with a plausible mechanism, independent
annotation evidence or genuinely higher-resolution CT. A separate accuracy
paper does not currently have validated superiority and is conditional.
The S4 hybrid candidate remains frozen.

## S5 prospective fixed-model comparison on original AMOS100 holdout

Next priority is generalization of the already-locked hybrid candidate, not
another training run. Use the original **100 heldout AMOS CTs** from
Dataset701 (source split manifest and corresponding Dataset702 frozen plan
must agree). All excluded from Dataset702 training and development by
source ID. Earlier C0 outcomes on these 100 were examined, and cross-source
image overlap screening does not prove no duplicate patients. This is a
historical heldout comparative benchmark, **not a genuinely fresh independent
confirmatory test**. S4 models have not been evaluated on this holdout in the
reported runs. No model selection, fine-tuning, calibration or changes after
seeing holdout scores. If gate fails, report the negative result, do not tune
against this cohort. Seek fresh independent clinical cohort for validation
in addition to this benchmark. Previously inspected TS76 holdout stays
untouched in S5.

Five locked arms: C2, frozen quant, dense FT, QAT quant, QAT explicit spike.
Verify original S4 SUCCESS summary hash, eight manifests, exact C2/S3 weights
and scales, plans, split, versions, GPU class, T8, 128^3 patch, .5 step,
Gaussian blend and checkpoint mirroring axes; same FP32 forwards and
nnU-Net default FP16 aggregation as S4. Use official nnU-Net v2.8.1
DefaultPreprocessor.run_case(image_files, None, plans, config, dataset_json)
on full CT; no reference label supplied in preprocessing/inference.
Restore native CT shape/geometry, compare unchanged prepared AMOS masks.
Assert CT/reference shape/affine alignment, save predictions and complete
per-case checksums and metrics privately. No silent exclusions; if any
geometry or data failure, stop and preserve error. Native metrics as S4
with explicit absent-reference handling: Dice/IoU 1 if both empty, 0 if
one empty; HD95 undefined if either empty; NSD 0 if only one empty and
undefined if both empty. Count absent reference glands and report
reference-present glands and bilateral-reference-present patient subset
as sensitivity check. Boundary distances approximate on nonorthogonal
affines; count, do not overstate exact surface distances.

Primary patient-level bilateral mean Dice, paired bootstrap 10k resamples
with S4 fixed seed. Report left/right, median, tail, small/reference-present
strata, HD95/NSD, IoU, volume error, operation counts and quant-spike
voxel equality. Small glands defined as present reference <1500 mm3,
patients as at least one small gland. All 100 patients retained.
S5 engineering gates (prospective; not clinical margin):
- lower 95% paired CI bound spike−C2 >−.005 and spike−dense FT >−.005;
- modeled conv-operation saving >=5%;
- max native voxel disagreement between quant and spike <=1e-5 and
  max absolute bilateral Dice difference <=.001.
Report all metrics regardless of gate. No superiority or energy claim.
The same signed quantized weights can be implemented with sparse ANN
kernels; quant-spike equality is not proof of a uniquely spiking advantage.

### Execution

```bash
git pull --ff-only origin research/adrenaspike3d
bash scripts/submit_c2_s5_amos_holdout.sh
```

One GPU array with eight shards, max two simultaneous; 1 MI300X per shard,
8 CPU cores, 64 GB, 24-hour per-shard walltime limit, not estimated
runtime. Dependent CPU summary 4 cores, 16 GB, 1-hour limit including
checksum validation. Outputs separate to S4:
`runs/c2_s5_amos_holdout/<array_job_id>/summary.json`, private CSV,
manifests, case JSON and predictions. Return only aggregate stdout:
`cat "$(ls -t c2_s5_summary.*.out | head -1)"`.
Do not change branch HEAD or local scripts until jobs finish. Syntax,
synthetic native scoring/empty-reference and complete 100-case mock
cohort + summary tested off-cluster; actual ROCm, nnU-Net preprocessing
and source masks need Kelvin2 verification. No actual jobs submitted by
assistant.

## Publication direction and hardware requirement

Even a successful S5 is software accuracy retention, not validated
clinical performance or actual energy efficiency. Decide platform and
collaborator access for genuine event-sparse implementation (FPGA or
neuromorphic). Compare optimized dense C2, quantized ANN (including
efficient sparse/integer implementation if supported) and event-coded
QAT on matched inputs and precision, report end-to-end energy, latency,
memory, accuracy and layer/system coverage; include routing/state and
dense remaining layers. A dense GPU timestep simulation is not an
efficient implementation; optional controlled GPU measurements may
document overhead, not demonstrate neuromorphic savings. Independent
cohort and hardware access are open coordination tasks. Prioritize a
single sound SNN paper over promising two without complete evidence.
