# START HERE — AdrenaSpike3D research handoff and manuscript map

**Date:** 2026-11-10. Branch: `research/adrenaspike3d`. Repository: `mfayemiwo/adrenal_segmentation`.

## CURRENT STATUS — 1 January 2027 (read this first; earlier entries below are historical)

**Goal:** publish one or two rigorous papers on adrenal gland segmentation and SNN value. The accuracy goal is mean patient bilateral Dice >0.90 (not yet achieved); the SNN goal is matched segmentation accuracy with lower measured hardware energy. No energy saving or uniquely temporal accuracy benefit has yet been established.

### Completed experiments and decisions

| Experiment | Result | Decision |
|---|---|---|
| C2: Dataset702 3D nnU-Net fold 0 | Full-volume development 158 patients: mean bilateral Dice 0.852726453906397, median 0.901640500456401; left 0.8512996100790222, right 0.8541532977337718; 3 left and 1 right Dice zeros. S4 clarified historical C2 small-patient bilateral Dice .65216, individual small-gland Dice .58904. | Frozen baseline; median already >0.90 but mean remains below target. |
| Strong refiners | Prior investigator handoff: routed-gland changes -0.044 and -0.050, confidence intervals entirely negative; patient mean ~0.853 to 0.840. | Stop refiner work per earlier rule; do not spend additional GPU time on the same approach. Raw refiner logs still need archival verification. |
| C2b ResEnc-L + per-sample Dice | No final checkpoint or validation score; pseudo Dice zero throughout reported training through epoch 236. | Stop, not a measured full-volume Dice of zero. Architecture and loss changed together; cause unresolved. |
| S0 | Frozen C2 architecture and validation membership audit completed; 31,196,399 parameters, 128^3 patches at 1.5 mm isotropic. | Baseline confirmed. |
| S1 | 12 dev patients/36 diagnostic patches: analog .83465944, T1 signed spike .83531577, exact quantizer label agreement. | Local savings only; S2 found bottleneck contributes just .02222% of model conv MACs. |
| S2 | Two late decoder convs (36.96584% of dense conv MACs), T8 jointly frozen: .83607145 vs .85064908 analog patch Dice, delta -.01457763. Modeled saving 15.9808%. | Failed accuracy gate; stop unchanged zero-shot candidate. |
| S3 | 24 fresh dev patients/72 diagnostic patches: C2 .85349358, frozen quant .82826493, dense FT .85421939, QAT spike and quant .85580075. Delta +.00230716 vs C2, +.00158136 vs dense FT; 15.9441% modeled convolution-operation saving, exact patch-label agreement. | All five exploratory gates passed; proceed to frozen S4. Not whole-volume accuracy, not measured energy. |
| S4 | 158 full-volume dev CTs: C2 .85272040, dense FT .85152247, frozen quant .82757486, QAT spike/quant .84950573; 16.4857% modeled conv-operation reduction; exact native label agreement; all 8 gates passed. | Freeze candidate; small statistically supported accuracy loss within predeclared margin, not a measured energy saving. |
| C3 resolution audit | Job 11450500 success. All 158 dev and 895 TS train CTs distributed at ~1.5 mm isotropic; AMOS max-axis median 5 mm. C2 individual gland Dice .5890 / .8653 / .9122 by size. | Defer 1 mm full training; no new resolution contrast within dev. |
| C3 failure audit | Job 11450588 success. 35/48 small C2 glands Dice <.75: 12 FP-dominant, 10 FN-dominant, 9 mixed, 1 nonempty no overlap, 3 empty. 64-case reference review plan UNREVIEWED. | No simple fix; avoid more exploratory accuracy tuning absent new evidence. |
| S5 AMOS historical holdout | Frozen five-arm protocol and scripts prepared; results not yet received. | Next run; no tuning on holdout. |

### Immediate next action — S4 complete, do not resubmit

Investigator-reported S4 array job **11432895** completed. See [S4 full results and next steps](c2_s4_result_and_c3_resolution_audit.md) and [aggregate output](results/c2_s4_summary_11432895.json). Full S4 native patient results remain on Kelvin2. The spike-vs-C2 paired difference -.00321467, CI [-.00452730,-.00182126], meets the -.005 engineering margin but is a small accuracy loss. QAT spike and quant have exactly identical native predictions; no uniquely spiking accuracy improvement.

Patients without small glands (126): C2 .90366312, SNN .90125277. Patients with any reference gland <1500 mm3 (32): C2 .65213344, SNN .64575175; individual small glands (48): C2 .58900985, SNN .58194635. The subgroup is a descriptive research concern, not grounds for dropping cases.

C3 resolution audit **completed**, job 11450500. All dev scans have the
same distributed 1.5 mm grid; 895 TS train likewise, 200 AMOS train
variable (max-axis median 5 mm). 992/1253 prepared headers lack explicit
spatial units; presumed mm as in S4, verify source convention. C2 individual
gland Dice .5890 (48 <1500 mm3), .8653 (70 1500–<3000), .9122 (198 >=3000).
No evidence of causal spacing effect; no genuine acquired detail added by
upsampling. See [C3 resolution audit result and failure plan](c3_resolution_result_and_failure_plan.md).

**C3 failure audit complete**, SLURM 11450588. Both over- and
undersegmentation, missed glands and mixed errors; no uniform correction.
Thin recorded acquisition <=1.25 mm has lowest dev Dice .7493 (23 cases),
small-patient subset .4146 (6); association only. No qualified annotation
review yet. 64-case blinded review plan prepared; optional reviewer
montages via `sbatch --export=ALL,C3_FAILURE_JOB_ID=11450588 scripts/run_c3_blinded_review_montages.sbatch`.
Defer 1 mm retraining, avoid another refiner/C2b or unfocused tuning.
See [C3 findings and S5 protocol](c3_failure_result_and_s5_amos_protocol.md).

**Next execution: S5 frozen historical AMOS100 holdout**. This cohort
was excluded from Dataset702 model fitting/development, but earlier C0
scores were examined and cross-source patient independence is not proven;
not a fresh confirmatory cohort. Lock every setting/weight to S4.
No selection/tuning on holdout.

```bash
git pull --ff-only origin research/adrenaspike3d
bash scripts/submit_c2_s5_amos_holdout.sh
# after all jobs and CPU summary finish:
cat "$(ls -t c2_s5_summary.*.out | head -1)"
```

Eight GPU shards max two simultaneous, 24h limits each, 1h CPU summary.
Return aggregate only; no patient outputs to GitHub. Do not pull other
commits during jobs. Confirm genuinely independent cohort and actual
event-sparse hardware access with collaborators (FPGA/neuromorphic).
Quantized ANN comparison mandatory; no energy claim from simulation.
Accuracy paper conditional on validated new method, target >.90 mean
not yet met. Prioritize one rigorous SNN paper before promising two.

### Supporting records (read in this order for a fresh conversation)

- [Evidence register](research_evidence_register_2026-11-10.md) (latest entries supersede historical statements).
- [C2b stopping decision and S0](c2b_stopping_decision_2026-12-15.md).
- [S1 result and S2 protocol](c2_s1_result_and_s2_layer_screen.md).
- [S2 result and S3 protocol](c2_s2_result_and_s3_qat_protocol.md).
- [S3 result and S4 protocol](c2_s3_result_and_s4_full_volume_protocol.md).
- [S4 result and C3 resolution audit](c2_s4_result_and_c3_resolution_audit.md).
- [C3 resolution audit result and failure plan](c3_resolution_result_and_failure_plan.md).
- [C3 failure result and S5 AMOS protocol](c3_failure_result_and_s5_amos_protocol.md).
- [Original prospective protocol](adrenaspike3d_prospective_experiment_protocol_2026-11-10.md) and [energy methodology](energy_efficiency_evaluation.md).

**Workflow:** assistant updates code and records on this GitHub branch; investigator pulls and runs SLURM SBATCH scripts with the established ROCm/Python modules and project .venv on Kelvin2. Do not claim remote HPC access. Update this current status and the evidence register after every reported experiment and protocol decision. Archive full artifacts privately. Summary values reported by investigator are not direct inspections of cluster files.

---

**If a future conversation loses historical context, read these two files FIRST:**
1. `docs/research_evidence_register_2026-11-10.md` — numerical results, dataset cohorts, provenance, postprocessing failures, energy telemetry and the exact per-case and raw-trial file paths.
2. `docs/adrenaspike3d_prospective_experiment_protocol_2026-11-10.md` — predeclared next experiments, fairness rules, external data safeguards and hypotheses for CNN vs matched 3D analog vs SNN.

**Additional methods:** `docs/nnunet_postprocessing_without_inference.md`; `docs/energy_efficiency_evaluation.md`; `docs/anatomy_phase2_plan.md`. Older Word reports in `docs/` are historical and may reflect older 2.5D or experimental settings; do not supersede the validated register.

## Headline measured results, NOT targets

- AMOS 100 independent full-volume CTs, 3D nnU-Net (fold 0, Dataset701): **mean bilateral Dice 0.806184**, left **0.811935**, right **0.800433**, original hard cases retained.
- Measured MI300X whole-predict GPU-socket energy: **49.319 ± 0.157 kJ/CT**, end-to-end **76.563 ± 0.057 s/CT** over **3 runs × 100 CTs**; AMD-SMI power counter agreed with independently integrated sampled power. VRAM **6.165 GiB** after correcting MB reporting. These are repeated GPU inference executions of **one checkpoint**, not independent training seeds.
- Postprocessing **negative**: largest-component Dice **0.80363**; relative15 Dice **0.80606**; raw **0.80618**. Anatomy/laterality mixup explained in `amos_0346`. Do not silently omit these.
- TotalSegmentator v3 from 1,939 CTs: **1,053** bilateral training candidates, **76** bilateral official test cases, 59 unilateral and 751 empty. **Not clinically validated.**
- Image overlap screen: 300 AMOS × 1129 eligible TS CTs, 0 exact and 0 high-similarity matches; not proof of no patient overlap.
- SNN historical 2.5D GT-z-cropped exploratory ~0.7313 and analog ~0.7311 **cannot** be compared to the nnU-Net full CT benchmark. A fully 3D matched CNN/SNN model has not yet been trained/evaluated to demonstrate benefit.
- >0.90 patient-level Dice is the **target**, not an achieved result; DOI `10.1007/s10278-025-01449-y` reported .91-.93 using a different 40-case AMOS evaluation protocol.

## Kelvin2 project and archival protection

`/mnt/userapps/isrcdl_apps/mfayemiwo/DaisyProject/adrenal_segmentation`

All primary original result files remain on Kelvin2. The GitHub register is **not** a backup of patient-derived NIfTIs or large model weights. Preserve scripts + raw evidence with:

```bash
cd /mnt/userapps/isrcdl_apps/mfayemiwo/DaisyProject/adrenal_segmentation
git checkout research/adrenaspike3d
git pull origin research/adrenaspike3d
sbatch scripts/archive_adrenal_manuscript_results.sbatch
```

This OPTIONAL job freezes original metrics/power traces and hashes; creates a local tar with the model checkpoint and prediction masks; the tar + SHA256 must then be copied to approved **independent** institutional storage. **Do not upload to a public repo or unrelated cloud storage.**

## Next execution: independent source-annotation review, without GPU training

```bash
sbatch scripts/run_totalseg_v3_adrenal_qc.sbatch
```

Outputs local `runs/totalsegmentator_v3_qc_plan/plan_summary.json`, 60 selected official-training review rows and 15 official-test review rows, plus CT/reference-label montages in two subfolders. Requires human annotation QC review; nothing is automatically marked as accepted.

Next, prep the completely separate 76-case **external test only** input/label dataset:

```bash
sbatch scripts/prepare_totalseg_external_adrenal_test.sbatch
```

This step does not run the model and does not touch the AMOS trained checkpoint. Evaluate it later with `scripts/evaluate_totalseg_external_adrenal.sbatch` **only after** independent source-label/provenance review and a valid signed QC gate from `scripts/validate_totalseg_v3_qc_review.py`. The GPU job now verifies the gate and blocks without it. See `docs/totalseg_v3_adrenal_annotation_qc_rubric.md` for the completed review CSV, attestation and correct commands. Sampled QC does not approve all 76 labels; external results remain exploratory until limitations are addressed.

Do NOT mix official TotalSegmentator test CTs into training. Do NOT change original 100 AMOS heldout cohort. For Paper II's ACTS-3D, work on `research/acts3d-algorithm` separately; no branch-switching on a busy Paper I HPC checkout.

## Recordkeeping obligations

Every next model run needs commit SHA, source CT cohort and frozen IDs, split manifest, training seed/hyperparameters, SLURM ID, model checkpoint hash, test protocol, full-case score CSV, energy JSON/CSV and failure/anatomical QC notes. Update the evidence register and snapshot after each run, regardless of whether the result helps the hypothesis. Never invent a high Dice or SNN efficiency gain to support publication.

## Current external CNN strategy update — 2026-11-10

The investigator cancelled the signoff-gated external job and chose to **skip human source-label review** for the upcoming external test. Treat it as **exploratory unreviewed**. The original QC-gated script remains unchanged for later independent validation. To run the distinct frozen-cohort unreviewed job:

```bash
cd /mnt/userapps/isrcdl_apps/mfayemiwo/DaisyProject/adrenal_segmentation
git pull --ff-only origin research/adrenaspike3d
sbatch scripts/evaluate_totalseg_external_unreviewed.sbatch
```

Outputs: `runs/nnunet3d_external_tsv3_metrics_fold0_unreviewed.summary.json` and per-patient CSV, predictions `runs/nnunet3d_external_tsv3_predictions_fold0_unreviewed`, provenance `runs/nnunet3d_external_tsv3_unreviewed_provenance.json`. Do not imply manual source QA occurred. Do not tune architecture or postprocessing on this heldout cohort. Evaluate all 76 frozen cases regardless of score; after reading its results, continue CNN+SNN development on a separate internal training/validation cohort.

See the latest `E11` in `docs/research_evidence_register_2026-11-10.md`.

## Troubleshooting external CT NIfTI geometry — 2026-11-11

The first `evaluate_totalseg_external_unreviewed.sbatch` **FAILED**, not scored:
SimpleITK/ITK did not support orthonormal direction cosines in at least one original TotalSegmentator CT. Only 3/76 prediction masks exist and no summary was produced. Preserve these partial results and log, do not claim external Dice.

**Repaired, tested 2-stage workflow:**

```bash
cd /mnt/userapps/isrcdl_apps/mfayemiwo/DaisyProject/adrenal_segmentation
git pull --ff-only origin research/adrenaspike3d
J1=$(sbatch --parsable scripts/prepare_totalseg_external_ct_geometry.sbatch)
J2=$(sbatch --parsable --dependency=afterok:$J1 scripts/run_totalseg_external_ortho_inference.sbatch)
echo "CT-only geometry repair job $J1; subsequent MI300X inference job $J2"
```

Read geometry summary `nnunet_raw/ExternalTotalSegV3AdrenalOrtho_v1/geometry_manifest.json`; restored native predictions `runs/nnunet3d_external_tsv3_native_predictions_fold0`; final summary `runs/nnunet3d_external_tsv3_metrics_fold0_ortho_native_unreviewed.summary.json`.

Both newly authored scripts preserve the original 76 source CT/labels and AMOS model. Only CTs with nonorthogonal/ITK-incompatible headers are regridded into world RAS; output gland masks are mapped back to **original native CT geometry** with nearest-neighbor before scoring. Label masks do not influence CT-space inference preparation. Synthetic end-to-end CI test passed. This is still exploratory **unreviewed** external test evaluation with no architecture selection on its results. Detailed methods and original error are in E12 of the evidence register.

## Completed external test and next experimental phase — 2026-11-16

The original AMOS-only nnU-Net CNN completed external testing **76/76** TotalSegmentator v3 official test CTs after CT-only affine fixes for **nine** incompatible CT inputs. **Mean bilateral Dice 0.6682536367697085** versus original AMOS holdout 100-case **0.8061840313892723** (different cohorts, unpaired). Original external mask annotations are **not manually checked**; full left/right HD95/NSD and bootstrap summary contents still need to be inspected at `runs/nnunet3d_external_tsv3_metrics_fold0_ortho_native_unreviewed.summary.json`. Source result, partial original failed inference and nine-case geometry evidence preserved in E12/E13 of the research register. No SNN efficiency claim yet.

**New expanded-data CNN preparatory stage (no training submitted):**

```bash
cd /mnt/userapps/isrcdl_apps/mfayemiwo/DaisyProject/adrenal_segmentation
git pull --ff-only origin research/adrenaspike3d
python -u scripts/report_external_tsv3_unreviewed.py
sbatch scripts/prepare_expanded_amos_tsv3_dataset702.sbatch
```

CPU preparation creates `runs/expanded_dataset702/plan.json` and `nnunet_raw/Dataset702_AMOSTotalSegAdrenalCT`, **never** overwriting Dataset701 or reading official test CTs for training. The frozen split is original AMOS train **200**, TS official train candidates **1053** split **895 train + 158 internal validation**, total **1253 raw imagesTr, 1095 fold0 training and 158 fold0 validation**. Original 100 AMOS holdout and all 109 official TotalSegmentator test cases remain untouched and excluded. The source masks are validated mechanically but **no clinical annotation quality review** has been completed.

After the Dataset702 preparation log reports SUCCESS and separate folder sizes/storage use are verified, submit:

```bash
sbatch scripts/preprocess_expanded_amos_tsv3_dataset702.sbatch
```

This CPU-only job runs nnU-Net fingerprint/preprocessing and installs the frozen `splits_final.json`; it does not train. Only once that is confirmed, separately submit the MI300X job:

```bash
sbatch scripts/train_expanded_amos_tsv3_dataset702.sbatch
```

Model weights are isolated to `nnunet_results/Dataset702_AMOSTotalSegAdrenalCT`. Training may need SLURM resubmission to resume checkpoint. Do not use the observed external Dice to choose any model hyperparameters. Prepare matched C3 analog/C4 genuine 3D SNN refiners after developing a credible C2 expanded-data CNN using internal validation; preserve full-volume energy protocol and all failures.

## Current queued jobs and external failure distribution — 2026-11-16

Completed unreviewed external AMOS-only nnU-Net on 76/76 TotalSegmentator official-test bilateral cases:
- **mean bilateral Dice 0.6682536367697084; sample SD 0.3021735302897953; median 0.8109285387468024**, left mean 0.6676954722695573, right mean 0.6688118012698596.
- 16/76 bilateral Dice below 0.50; 11/76 below 0.20; 6/76 bilateral Dice exactly zero; 6/76 at least 0.90; 8 empty predicted left masks, 9 empty predicted right masks. Counts overlap. 9 regridded CTs had mean bilateral Dice 0.6671142014744535 (not a causal comparison).
- Source complete `runs/nnunet3d_external_tsv3_failure_audit_unreviewed.json`, original 76-row `runs/nnunet3d_external_tsv3_metrics_fold0_ortho_native_unreviewed.csv`, and `runs/nnunet3d_external_tsv3_metrics_fold0_ortho_native_unreviewed.summary.json`. Data unreviewed, old evaluator physical HD95/NSD approximate for 9 sheared native grids. Full register E15 details.

**Submitted SLURM jobs, completion unverified:**
- `11026503`: `scripts/archive_adrenal_manuscript_results.sbatch` (back up raw paper evidence, including external Dice).
- `11026504`: `scripts/prepare_expanded_amos_tsv3_dataset702.sbatch`, `afterok:11026503` dependency.

Check `squeue -j 11026503,11026504` and `sacct -j 11026503,11026504 --format=JobID,JobName,State,ExitCode,Elapsed`. The full new dataset is NOT prepared until Dataset702 output reports SUCCESS. Only then submit CPU-only `scripts/preprocess_expanded_amos_tsv3_dataset702.sbatch`. The final GPU training job `scripts/train_expanded_amos_tsv3_dataset702.sbatch` must wait for fold0 preprocessing and installation. External observed scores must not drive model selection.

Original 3-run GPU socket energy baseline remains **49.319 ± 0.157 kJ/full AMOS CT**, latency **76.563 ± 0.057 s/full AMOS CT**; no matched full-volume SNN energy study yet.

## Full external distance metrics and CI, reported 2026-11-17

Original AMOS-only Dataset701 nnU-Net model on **all 76 TotalSegmentator v3 official-test bilateral-labelled CTs**, exploratory (source labels unreviewed):
- Mean left Dice **0.6676954722695573**, right **0.6688118012698595**, bilateral **0.6682536367697085**, each **76/76**.
- 95% patient bootstrap CI, n=76/10k draws/seed=20261110: left **[0.5939310002957708, 0.7370892077674296]**; right **[0.5967355321176755, 0.7364344924941189]**; bilateral **[0.5989608291793763, 0.7332477808211579]**.
- Left HD95 **9.42723013920646 mm (68/76 defined)**; right HD95 **3.24714968569406 mm (67/76 defined)**. Left NSD@2mm **0.8308720085785088 (68/76)**; right **0.8741154443036228 (67/76)**.
- Empty predictions: left **8**, right **9** (boundary metrics NaN; Dice remains 0 for completely absent gland predictions). Nine original sheared affine cases require corrected world-space boundary-distance verification before final paper reporting; original Dice scores are on matched native voxel grids.
- The original exact summary file lives at `runs/nnunet3d_external_tsv3_metrics_fold0_ortho_native_unreviewed.summary.json`. All definitive values also stored in E16 of `docs/research_evidence_register_2026-11-10.md`.
- Queued but not confirmed completed: archival job **11026503**, dependent Dataset702 CPU preparation job **11026504**. Do not claim new training/validation has finished.

No achieved external score >0.90 in mean Dice and no full-volume SNN-vs-analog energy benefit is measured yet.


## Dataset702 COMPLETE source preparation and new safe nnU-Net CPU preprocessing (2026-11-17)

User-confirmed Kelvin2 job `11026504` output: **`SUCCESS: Dataset702 has 1253 development cases; 1095 fold0 train and 158 fold0 val`**. Original AMOS 200 source training and 1053 TotalSegmentator official training candidates prepared only. All original 100 AMOS heldout and 109 TotalSegmentator official tests excluded. Dataset preparation complete, model **NOT TRAINED**.

IMPORTANT: original `scripts/preprocess_expanded_amos_tsv3_dataset702.sbatch` was corrected before first preprocessing run. Upstream `nnUNetv2_preprocess` invokes `DefaultPreprocessor.run`, which **deletes the existing output directory before rebuilding it**, making resubmission destructive. The new SBATCH uses `nnUNetv2_plan_and_preprocess --no_pp` for planning only (if not yet done) and `scripts/resume_nnunet702_preprocessing.py` for CPU-based **individual, atomically checkpointed cases**. Completed volumes are retained across 24-hour SLURM limits. If the job exits **3**, it intentionally preserved cases before reaching its deadline and must be resubmitted unchanged. Do NOT use the original manual combined nnUNet plan-and-preprocess command again on partially completed Dataset702.

```bash
cd /mnt/userapps/isrcdl_apps/mfayemiwo/DaisyProject/adrenal_segmentation
git pull --ff-only origin research/adrenaspike3d
sbatch scripts/preprocess_expanded_amos_tsv3_dataset702.sbatch
```

Check progress using:
```bash
find nnunet_preprocessed/Dataset702_AMOSTotalSegAdrenalCT/nnUNetPlans_3d_fullres \
  -maxdepth 1 -name '*.pkl' | wc -l
grep -E 'INITIAL_INVENTORY|resume-preprocess|CHECKPOINT|SUCCESS|ERROR|STOP' dataset702_preprocess.*.out | tail -30
```
Expected final `.pkl` case count **1253**, plus source label copies, sampling-location metadata, `splits_final.json` **1095/158**, and a final `SUCCESS` message. If the job stops at walltime, submit the same SBATCH again (no re-preprocessing of valid completed CTs). The script requests 16 CPU cores, 192GB RAM and runs 4 nnU-Net workers by default; `NN702_WORKERS=2` can be supplied for lower RAM pressure. The MI300X GPU is reserved for subsequent fullres `scripts/train_expanded_amos_tsv3_dataset702.sbatch`. No GPU speedup is assumed for CPU-only ITK/NumPy preprocessing.

See `docs/research_evidence_register_2026-11-10.md` E17 for design and source audit.

## Dataset702 MI300X training SUCCEEDED; full summary still needed — 2026-11-20 / confirmed Nov 23

The 3D fullres original nnU-Net Dataset702 fold0 (1095 train / 158 development validation) **FINISHED** on Kelvin2:
- Output log `nnunet702_expanded.*.out` ends `SUCCESS: expanded-data nnU-Net Dataset702 fold0 finished.`.
- `Validation complete`, then `Mean Validation Dice: 0.8527264539063969` logged at **2026-11-20 17:10:22**. This is the nnU-Net validation aggregate, **not yet validated as patient-wise bilateral mean**.
- Model checkpoints (239M each) saved in `nnunet_results/Dataset702_AMOSTotalSegAdrenalCT/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0/`: `checkpoint_best.pth` 2026-11-20 15:53, `checkpoint_final.pth` 2026-11-20 16:11.
- `validation/summary.json`, `progress.png`, `training_log_2026_11_18_14_05_38.txt` exist in this fold folder. Full summary and SHA hashes are still unreported.
- Numerous ROCm `GridwiseOp` and `DeviceGroupedConvBwdWeightTwoStage` workspace warnings appeared, but no terminal error: nnU-Net completed validation and SBATCH confirmed success.
- Before claiming a publishable comparison, inspect `validation/summary.json` for foreground-class Dice/denominators and per-case results, preserve checkpoint SHA256 and run environment. Other AMOS and external scores are on DIFFERENT cohorts, not paired comparisons.

Recommended next Kelvin2 command:

```bash
cd /mnt/userapps/isrcdl_apps/mfayemiwo/DaisyProject/adrenal_segmentation
FOLD=nnunet_results/Dataset702_AMOSTotalSegAdrenalCT/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0
cat "$FOLD/validation/summary.json" | head -n 100
sha256sum "$FOLD/checkpoint_best.pth" "$FOLD/checkpoint_final.pth"
```

See E20 in `docs/research_evidence_register_2026-11-10.md`. Subsequent matched analog/refiner + true 3D SNN experiments and full-volume GPU-socket energy comparisons remain to be executed.
