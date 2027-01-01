# C3 resolution audit result and focused small-gland investigation

## Returned result

Investigator supplied successful stdout for Kelvin2 SLURM **11450500**, Git
fa55250eb5d852b37f3e4bcfe36154486f98ce5b, 1095 training and 158 development
cases. Parent S4 array 11432895, S4 code bc1e3128f0ba891a1c2324b2a4931b14fec8ba31.
Frozen split SHA256 da5a95ee5f05445a79897e68a77f08a2051e75f397d187145be1a35b08119219;
S4 summary SHA256 0c1cc5b2e688f4d790b8c5ef386f7a8a6f2f8cd47c489e83398a19bb3b5fbca2;
geometry manifest SHA256 e87a67adbd609a9d5f9950aa89a9074b332d3855745006c488b153cf246c94be.
Original aggregate summary and private per-case files on HPC:
`runs/c3_resolution_audit/11450500/`. Successful execution reported by
investigator; files not inspected remotely.

### Stored NIfTI grid results

| Cohort | n | max axis <=1 mm | (1,1.5] mm | (1.5,2.5] mm | >2.5 mm | Grid changed during preparation |
|---|---:|---:|---:|---:|---:|---:|
| Train | 1095 | 0 | 898 | 38 | 159 | 51 |
| Training AMOS | 200 | 0 | 3 | 38 | 159 | 0 |
| Training TotalSegmentator | 895 | 0 | 895 | 0 | 0 | 51 |
| Development | 158 | 0 | 158 | 0 | 0 | 10 |

All TS distributed CTs (including dev) are approximately 1.5 mm isotropic
within numerical tolerance. AMOS training max-axis spacing median 5 mm,
range 1.25 to 5 mm, min-axis spacing median .68825 mm, median anisotropy
6.39386 (range 1.77778–11.03448). Train overall min max-axis spacing 1.25
and max 5 mm. 992/1253 prepared image headers had unknown spatial units;
the audit follows S4's mm assumption. This needs verification from source
conventions/metadata before manuscript claims. Original distributed TS
affines are distinct from original scanner acquisitions; actual acquisition
slice thickness may be in meta.csv. Geometry repair counts are not evidence
of artifacts causing error. No across-spacing contrast exists within dev.

| Reference individual gland volume | n glands | n patients represented | C2 Dice | SNN Dice |
|---|---:|---:|---:|---:|
| <1500 mm3 | 48 | 32 | .5890098473764679 | .5819463547810325 |
| 1500–<3000 mm3 | 70 | 58 | .8653053325693086 | .8620953611184503 |
| >=3000 mm3 | 198 | 118 | .9122010066532085 | .9099177263574038 |

Patient groups (mutually exclusive): small (any reference gland <1500 mm3)
32, C2 .6521334392877103 and SNN .645751752921187; other 126, C2
.9036631157017616 and SNN .901252769601552. All five C2 patients with
bilateral Dice <.50 and both spike losses >.03 occur in the small-patient group.
A fixed non-small mean .903663 would require the small-patient mean to rise
to approximately .88558 for overall C2 mean .90. That is arithmetic, not a
prediction or guarantee of feasibility. Individual gland strata and patient
groups are not interchangeable. Volume is an observed association, not
proof that size or annotation quality causes these failures; Dice is
intrinsically more sensitive to absolute boundary errors on smaller masks.

## Decision

**Defer, not permanently abandon, 1 mm full training.** For the distributed
TS development data, interpolation from 1.5 to 1 mm supplies no new acquired
anatomy, multiplies the number of voxels per physical volume by 3.375 and
may alter interpolation/optimization and context. It might help, but the
audit cannot establish a causal resolution effect, and no 1 mm model has
been tested. If genuinely higher-resolution original CT and independently
reviewed masks are accessible, reconsider a prospective resolution study.
Do not use just the 198 large glands or 126 non-small patients to assert
overall mean >.90. Preserve the full development cohort and frozen S4
candidate. The SNN study proceeds toward independent validation and real
hardware comparison independently of the accuracy exploration.

## Next bounded diagnostic step: C3 error decomposition

```bash
git pull --ff-only origin research/adrenaspike3d
sbatch scripts/run_c3_failure_audit.sbatch
# After completion:
cat "$(ls -t c3_failure_audit.*.out | head -1)"
```

No GPU, training, inference, image decoding or heldout cohort. CPU 4 cores,
16 GB, 30-minute limit. Reuse S4 metrics for all 158 dev patients, verify
the frozen split, metadata checksum/official training membership, original
S4 summary hash, manifests and native per-gland count consistency.
Retrieve recorded acquisition thickness for the 895 TS train and 158 TS dev
cases from frozen meta.csv (not from resampled headers); classify <=1.25,
(1.25,2.5], >2.5 mm and unknown. Cross-tabulate dev acquisition thickness
and small-patient group; report descriptively, no causal inference.

For C2 and QAT spike, report the three fixed reference-volume strata. Use
precision (undefined on empty predictions; disclose count), recall,
pred/reference volume ratio, FP and FN per reference voxel. For Dice <.75
descriptive error categories: empty prediction, nonempty zero overlap,
FP >2*FN, FN >2*FP, or mixed/tied. A false-positive designation is only
relative to the distributed mask, not proven clinical error. Do not change
the threshold after seeing results. Gland rows correlated within patient;
no independent-gland hypothesis tests. Results will guide whether there is
a plausible error mechanism worth targeting before retraining, not justify
dropping cases or retuning S4.

The job prepares a private source-only QC sample of all 32 small-patient
development cases and 32 seeded random other development controls, randomized
order, pseudonymous review IDs. Selection uses only frozen reference size,
not Dice or predictions. Source original distributed CT + separate left/right
labels; scores, sample stratum and model outputs withheld from reviewer.
The private paths and key are not anonymization of the source itself; keep
all artifacts in approved institutional storage. Optional, only if an
appropriately qualified reviewer is available:

```bash
sbatch --export=ALL,C3_FAILURE_JOB_ID=<completed-audit-job-id> scripts/run_c3_blinded_review_montages.sbatch
```

The existing reference-only montage renderer visualizes source labels, not
model results. Use full 3D viewer as needed. See [QC rubric](totalseg_v3_adrenal_annotation_qc_rubric.md).
Do not mark unreviewed cases accepted. Sample enriched by gland size, not
a representative estimate of population prevalence. Keep original masks,
score all original cases, document any independently adjudicated reference
in a separate version with a prospective evaluation protocol. No such
adjudication has occurred. If no reviewer available, label-based hypotheses
remain unverified; use only descriptive analysis and consider focusing
resources on independent/hardware evaluation.

Output: `runs/c3_failure_audit/<jobid>/summary.json` plus private case-level
CSVs, review plan/key. Return only aggregate stdout/errors. Optional
montages stay private; do not upload patient images. Syntax, synthetic
unit and synthetic complete 1095/158-case integration checks passed
off-cluster (mock metadata/metrics/placeholders); real source metadata
and HPC files need verification. Existing rendering script unchanged.
No new GPU job or retraining code has been submitted.
