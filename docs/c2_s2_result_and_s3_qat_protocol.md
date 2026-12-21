# S2 result and S3 learned joint conversion protocol

## S2 completed (job 11357321)

Git 835fa3bd21aab1bb9a0cb1b36c90460247d41280. Checkpoint and frozen
split SHA256 checks passed, all six target paths resolved, synthetic
event and valid MAC checks passed. New 12 development patients, 36 diagnostic
patches, trained weights frozen. Baseline Dice 0.8506490772 (not whole-volume
C2 Dice 0.8527264539). These are user-supplied run aggregates.

| Target | Share of dense valid conv MACs | Bias-only zero-input Dice | T=8 patch Dice | T=8 mean delta | T=8 modeled model conv saving |
|---|---:|---:|---:|---:|---:|
| encoder stage 5 second | .02222% | .84946033 | .850716 | +.000067 | .00559% |
| encoder stage 0 second | 12.38646% | .00048389 | .821989 | -.028660 | 7.946% |
| encoder stage 1 second | 6.09646% | 0 | .845201 | -.005448 | 2.396% |
| decoder stage 3 first | 12.19292% | 0 | .85291405 | +.00226497 | 5.67352% |
| decoder stage 4 first | 24.77292% | 0 | .85005005 | -.00059903 | 10.27871% |
| decoder stage 4 second | 12.38646% | 0 | .84939059 | -.00125849 | -.06638% |

Dense valid convolution MACs per 128^3 patch = 460,832,245,504.
The S1 bottleneck is ablation-tolerant and accounts for only 0.02222%
of model conv MACs, so its ~99.89% local modeled saving cannot deliver
meaningful model-wide savings. The two selected first decoder convolutions
jointly contain 36.96584% of dense convolution cost and each zero-input
ablation yields Dice 0.

S2 selected T=8 at both decoder stages 3 and 4. Joint spiking and matched
quantization Dice identical (0.8360714462); paired mean loss -0.0145776310,
worst patient -0.0483214316, two patients >.03 loss. Model convolution
saving 15.98076519%, maximum quant/spike label disagreement zero and
maximum logit absolute error .1596927643 (do not claim bitwise logit
identity). Joint zero-input Dice 0. S2 gate failed both accuracy criteria;
do not advance this unchanged zero-shot joint candidate to whole-volume
validation. Do not tune additional zero-shot settings against these cases.

## S3: learned recovery of the joint code

The next experiment changes training, not S2's decision. Use signed fixed
T=8 quantization-aware fine-tuning (QAT) of exactly the two selected
convolutions (stage 3 first, stage 4 first), retaining their original S2
positive/negative clipping scales. The quantized forward is mathematically
code-equivalent to explicit signed phase-accumulator event convolution
(up to numerical roundoff); identity straight-through gradient permits
supervised weight updates. This is **not** recurrent spiking-neuron learning,
and cannot establish a uniquely spiking accuracy improvement. It tests
whether a useful hybrid event-coded network can recover accuracy with learned
weights and preserve modeled operation savings.

### Matched controls and data

* Original frozen C2 teacher and original frozen joint quantized baseline.
* Dense fine-tuned C2 arm and QAT fine-tuned arm: same initial checkpoint,
  same two trainable convolution weights/biases, same trainable parameter
  count, same CT crops, same supervised CE + foreground soft Dice loss
  plus frozen C2 distillation (temperature 2, additive KL weight .25).
  Remaining parameters frozen. Fixed AdamW LR 3e-4, weight decay 1e-4,
  gradient norm clipping 1, FP32, 512 updates per arm, no dev-based early
  stopping or hyperparameter selection. Evaluation-mode normalization
  and dropout behavior with gradients enabled for trainable convolutions.
* Deterministically select 256 distinct training cases (48 AMOS and 208
  TotalSeg) from frozen 1095-case training partition. One jittered
  reference-foreground crop and one uniform crop per case, with random
  crops only if a case has no foreground. No holdout or dev data used in
  training. This subset and schedule are proposed compute-bounded pilot
  choices, not final training on the entire 1095.
* Evaluate fixed final weights on 24 distinct dev patients excluded from
  both S1 and S2 (72 diagnostic patches, two label-centred and one random
  per patient). Compare dense, original joint quantization, dense fine-tuned,
  learned quantized, actual explicit T8 IF, and learned zero-input arms.
  Same patient-level diagnostic means and empty-reference FP as S2.
* The QAT spike inference gate requires mean paired delta >= -.005
  and worst patient delta >= -.03 vs **both** frozen C2 and matched dense
  fine-tune, input ablation fails Dice gate, modeled whole-model convolution
  reduction >=5%, max quant/spike label disagreement <=1e-5.
  Compare additionally to frozen quantized joint candidate. Exploratory
  criteria only; no formal noninferiority, clinical, or energy claim.

If successful, lock final learned weights and evaluate full dev158 with
identical sliding-window/TTA and paired patient outcomes, then a fresh
external confirmatory cohort. If failed, report the failure and consider
a separately designed end-to-end temporal SNN with parameter-/training-
matched dense and quantized controls; do not repeatedly adjust based on
the same dev samples. Actual hardware measurement and sparse nonspiking
comparison remain necessary to attribute efficiency benefits to neuromorphic
execution. A separate accuracy paper requires evidence of a distinct
methodological contribution, not merely segmentation results.

## Execution

`sbatch scripts/run_c2_s3_qat_recovery.sbatch`. One MI300X, 64 GB host RAM,
eight cores, **24-hour walltime allocation** (not a runtime estimate).
Requires local S2 job 11357321 manifest and summary, fixed C2 checkpoint
and frozen split hashes. Saves only changed decoder weights, progress
checkpoints and metrics locally; no patient-specific data or weights to
public GitHub. Local Python and shell syntax checked; no available
PyTorch/ROCm off-cluster. Synthetic checks run before loading actual data.
