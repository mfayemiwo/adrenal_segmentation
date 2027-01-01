# S4 whole-volume result and next steps (reported 1 January 2027)

## Evidence and decision

Investigator supplied completed aggregate stdout for array job **11432895**:
`SUCCESS: S4 158-patient full-volume development audit .../runs/c2_s4_full_volume/11432895`.
Complete aggregate [summary JSON](results/c2_s4_summary_11432895.json) transcribed from the
supplied stdout, with no patient identifiers. Original local summary, native
predictions, case JSON, patient CSV, eight shard manifests and SLURM logs should
be retained and archived privately. Exact execution commit and weight hashes
remain in the local manifests, not shown in the supplied stdout.

Protocol: [S4 prospective experiment](c2_s3_result_and_s4_full_volume_protocol.md).
158 development patients, 110 outside the S1–S3 diagnostic patch screens,
32 with at least one reference gland <1500 mm3, 48 individual small glands.
All 8 prespecified engineering gates passed. **Advance under the existing
protocol, not an accuracy superiority claim.** Freeze S3/S4 learned weights,
scales, T=8 and inference settings; do not rerun or retune against dev158.

| Arm | Bilateral mean Dice | Median | NSD@2mm | HD95 mm (defined only) | Small-gland mean |
|---|---:|---:|---:|---:|---:|
| Historical C2 | .85272645 | .90164050 | — | — | .58904462 |
| Recomputed C2 | .85272040 | .90177550 | .93762300 | 2.09166693 | .58900985 |
| Frozen joint quantization | .82757486 | .87996048 | .92252069 | 2.29525544 | .56183979 |
| Dense fine-tune | .85152247 | .90020116 | .93842664 | 2.12012238 | .58711305 |
| QAT quantized | .84950573 | .89693641 | .93695507 | 2.13981319 | .58194635 |
| QAT explicit signed events | .84950573 | .89693641 | .93695507 | 2.13981319 | .58194635 |

Paired bootstrap deltas (10,000 patient resamples, descriptive development CIs):

| Comparison | Mean difference | 95% CI |
|---|---:|---:|
| Recomputed vs historical C2 | -.00000606 | [-.00003283, +.00001640] |
| QAT spike vs recomputed C2 | -.00321467 | [-.00452730, -.00182126] |
| QAT spike vs historical C2 | -.00322073 | [-.00453229, -.00182823] |
| QAT spike vs dense FT | -.00201674 | [-.00335834, -.00075789] |
| QAT spike vs frozen quant | +.02193087 | [+.01693062, +.02715993] |
| QAT spike vs QAT quant | 0 | [0, 0] |

Both C2 and matched dense FT have a higher mean Dice than the learned
hybrid; the confidence intervals for spike minus each are entirely negative.
Nevertheless the lower bounds exceed the prespecified -.005 research margin.
The QAT recovery restores 0.02193/0.02515 (~87%) of the score lost by frozen
quantization, not a uniquely spiking accuracy effect. Learned quant/spike
predicted native masks agree exactly (zero differing voxels across 158 CTs).
Model-wide modeled valid convolution operation reduction: 16.4857431%;
target SynOps/MAC .55402768 (44.597% reduction in target connection operations).
This is operation accounting, not measured energy, latency, or total system
cost. Dense timestep GPU simulation is not a sparse hardware implementation.

S4 small-gland and failure review (all development; do not filter for final
claims): for patients with at least one small gland (n=32), C2 .65213344,
spike .64575175, difference -.00638169 (CI [-.01108282,-.00050228]).
For 126 remaining patients, C2 .90366312 and spike .90125277. Across the 48
small glands, C2 .58900985, spike .58194635 (delta -.00706349). **Corrects
earlier informal shorthand .652 small-gland Dice: that is the bilateral
patient-level mean for the small-patient subset, not the small-gland mean.**
Overall 5 patients below .50 in both models; >=.90 in 82 C2 vs 78 spike;
three empty predictions in each (4 gland Dice zeros, one nonempty no overlap).
Two patients lose >.03 relative to C2. HD95 is defined on 313/316 glands
for both; 3 undefined; NSD includes zero on misses. C2/snn 110 previously
unscreened patients: .84014973/.83697782, delta -.00317191; still development
cases, not an independent test. No nonorthogonal native evaluation affines.

A full independent external evaluation on a genuinely unseen cohort remains
necessary; existing official test cohorts were previously inspected for the
AMOS-only model, so document that history and seek a new cohort for
confirmatory claims. For hardware work, compare identical QAT quantized ANN
and signed-event implementations with the original dense model; benchmark
actual energy including all remaining dense layers, state/event routing,
memory, and end-to-end overhead. Hardware/platform and independent cohort
are not yet specified. No extra training or hardware jobs have been submitted.

## Next accuracy step — C3-resolution audit

The non-small patient mean already exceeds .90. This motivates understanding
small-gland and image-resolution failure, not excluding such cases. Run the
read-only CPU audit before designing a 1 mm training run:

```bash
git pull --ff-only origin research/adrenaspike3d
sbatch scripts/run_c3_resolution_audit.sbatch
```

The script inventories stored CT grid spacings for all 1095 train and 158 dev
cases, using original TotalSegmentator affines recorded in the geometry
manifest and the linked AMOS CT header. Original acquisition slice thickness
is not inferred from a NIfTI affine. It validates frozen split hash, all 8
S4 manifests, reference volumes and S4 score reconstruction; summarizes
source max-axis spacing bins <=1, (1,1.5], (1.5,2.5], >2.5 mm, anisotropy,
prepared resolution, volume strata (<1500, 1500–<3000, >=3000 mm3), and
patient Dice by spacing and small-patient status. Gland means are descriptive,
not independent observations. Cross-tabulate size and spacing to identify
possible confounding; no causal claims or hypothesis tests here. Does not
review labels clinically or change data. Plan blinded clinically informed
annotation review separately if feasible, and retain all cases.

CPU 4 cores, 16 GB, 40-minute walltime limit, no GPU. Output
`runs/c3_resolution_audit/<SLURM_JOB_ID>/summary.json` and private CSVs.
Return only the aggregate stdout (`cat "$(ls -t c3_resolution_audit.*.out | head -1)"`)
and errors, no patient IDs. Python/shell syntax and synthetic value/grouping
checks passed locally; real NIfTI headers and local HPC manifests require
Kelvin2 verification (nibabel unavailable off-cluster).

Then preregister the C3-resolution training design: same frozen split,
same labels/loss, separate model/preprocessing folder, 1 mm target spacing,
preserve sufficient physical context, fair compute/resource comparison,
native-grid evaluation and paired development results including failures.
A 1 mm grid has 3.375x voxels per physical volume versus 1.5 mm and cannot
restore information absent in original acquisitions. If new training is
warranted, do not alter S4 frozen candidate or reuse independent test data
for model selection. No new C3 training code yet.
