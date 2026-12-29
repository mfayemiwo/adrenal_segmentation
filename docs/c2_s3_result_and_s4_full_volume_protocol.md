# S3 result and S4 prospective full-volume validation (29 December 2026)

## S3 successful recovery

Kelvin2 job 11364167, code 8949a962ae53310782ca8f5782aee507654e5c77.
Checkpoint and split hash verified. 256 training cases, 512 updates per arm,
276,576 trainable parameters per arm, training elapsed 8.4 min.
24 new development cases / 72 diagnostic patches, not whole-volume CT.

| Arm | Dice | Paired delta vs C2 | Worst patient delta vs C2 | Loss > .03 | Modeled total conv saving |
|---|---:|---:|---:|---:|---:|
| C2 | .8534935839 | 0 | 0 | 0 | 0 |
| Frozen joint quantization | .8282649287 | -.0252286552 | -.1042895956 | 8 | 15.9541% |
| Dense fine-tune | .8542193914 | +.0007258075 | -.0118191265 | 0 | 0 |
| QAT quantized | .8558007467 | +.0023071628 | -.0079777633 | 0 | 15.9441% |
| QAT explicit spike | .8558007467 | +.0023071628 | -.0079777633 | 0 | 15.9441% |
| QAT zero input | 0 | -.8534935839 | -.9587648382 | 24 | NA |

Spike minus matched dense fine-tune +.0015813553, worst -.0093646384.
Spike minus frozen joint quantization +.0275358180, worst -.0293852729.
All five prospective criteria passed, exact patch label agreement with
quantizer, max absolute logit difference .2222023 (not bitwise equality).
No evidence yet of a specifically temporal accuracy benefit; QAT is
code-equivalent to the signed phase-accumulator representation. This is
an exploratory, label-centred patch study. We advance per the S3 protocol.

## S4 frozen full-volume evaluation

No training, new calibration, threshold tuning, label-centred crop selection,
or external/holdout data. Lock the S3 job 11364167 decoder_final.pt, T=8,
scales, C2 checkpoint and split, and match the original nnU-Net full-volume
validation: fold0, 128^3 patches, 0.5 sliding step, Gaussian blending,
checkpoint mirror axes, native resolution export and gt_segmentations
reference. Use nnU-Net 2.8.1's own dataset, prediction and
convert_predicted_logits_to_segmentation_with_correct_shape APIs. The
original validation used default AMP. For *all* S4 arms, explicitly disable
autocast inside the mirrored network forward to match S3 FP32 arithmetic;
retain nnU-Net's default FP16 sliding-window accumulation. Recompute C2
under these settings, and retain its historic .8527264539 scores as an
audit comparator rather than assuming exact equivalence across precision.

Matched arms: C2, frozen joint quantization, dense fine-tune, QAT quantized,
QAT explicit signed event accumulation. Quant/spike have the same weights
and scales; only inference representation differs. Explicit per-timestep
dense convolution is a mathematical simulation, not sparse hardware.
Record actual TTA tile/event counts with consistency checks, simulated
valid-connection SynOps/MAC accounting, quant/spike native label
disagreement (including foreground union), and descriptive execution time,
not a controlled time or energy benchmark. Save all native segmentation
outputs and per-case metrics on HPC, never upload patient-level files to
public GitHub.

Primary outcome: patient bilateral Dice (left/right mean), 10,000 paired
patient bootstrap samples, percentile two-sided 95% CI. Also report left/right,
median, tail counts, zero detections, IoU, 2mm surface Dice (zero on missed
glands), HD95 among nonempty predictions with number undefined, and absolute
volume error. Boundary distance using reader spacing is approximate if
affine is nonorthogonal (count explicitly); reference volume uses affine
determinant. Small gland defined by reference <1500 mm3, report small
gland mean and small-patient subset separately, do not treat two glands
within patient as independent. Report all 158 and the 110 whose cases
were not used in the S1-S3 patch screens. These remain development cases
(and C2 historical outcomes have been inspected), not independent test data.

Proposed S4 engineering/accuracy decision criteria, set before S4 results:
- Recomputed FP32 C2 historical audit: absolute mean paired delta <=.001
  and mean absolute patient delta <=.005, otherwise investigate precision
  or reproduction before proceeding.
- Lower bound of paired 95% CI for QAT spike minus each of recomputed C2,
  historical C2 and dense fine-tune > -.005. This is a prespecified research
  margin, not a validated clinical noninferiority margin. Development
  CIs are descriptive, not a final confirmatory trial.
- On the 110 not used by S1-S3, mean delta vs both recomputed C2 and dense
  fine-tune >= -.005. Review small-gland and patient tails before external
  evaluation regardless of gate.
- Whole-model modeled convolution reduction >=5%; max per-case native
  quant/spike label disagreement <=1e-5 of all voxels and max patient
  bilateral Dice difference <=.001.

If successful, fix all parameters for an independent external evaluation
and a hardware study with an efficient sparse quantized ANN comparison.
No claim of superiority without independent paired statistical support;
no energy claim based on modeled arithmetic savings.

## Execution

```bash
git pull origin research/adrenaspike3d
bash scripts/submit_c2_s4_full_volume.sh
```

The wrapper submits 8 GPU shards (one MI300X, 8 cores, 64 GB host memory,
24h wall time per shard, max 2 simultaneous) and an automatically dependent
CPU summary job (40 minutes). Wall times are limits, not runtime estimates.
No changes to repository HEAD while jobs run; case records are written
atomically, and completed shards can be audited separately. The summary
requires identical shard manifests and exactly 158 complete patient records.

Output: runs/c2_s4_full_volume/<array_job_id>/summary.json and patient_metrics.csv;
logs c2_s4_full_volume.<array_job_id>_<shard>.out/.err and
c2_s4_summary.<summary_job_id>.out/.err. Return aggregate summary output only.

Off-cluster validation: Python/shell syntax, synthetic native overlap/empty
mask boundary metrics, synthetic complete 158-patient summary/CI/gate passed.
The source API was checked against nnU-Net v2.8.1. Real GPU execution and
native CT export still require Kelvin2 verification.
