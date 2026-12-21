# S1 result and S2 prospective exploratory layer screen (21 December 2026)

## S1 completed

Kelvin2 job 11294093, code commit 1b4d20ceaac7fda3aca956efd209723895d78825.
Frozen C2 checkpoint SHA256 0c9b3008789923d7abb74e7fff90d0cd94cc45be875a07c06bc6b8c6139f93ac.
Split SHA256 da5a95ee5f05445a79897e68a77f08a2051e75f397d187145be1a35b08119219.
Calibration on 8 training patients only, 36 diagnostic patches on 12
development patients. All synthetic checks passed. S1 stdout aggregate:

| T | analog/quant or spike patch Dice | spike synops / target valid dense MAC | firing rate |
|---|---:|---:|---:|
| Original analog | .8346594404 | 1 | NA |
| 1 | .8353157736 | .0011128472 | .0009779188 |
| 2 | .8346714304 | .0273868056 | .0127671984 |
| 4 | .8347537752 | .2138889757 | .0525295681 |
| 8 | .8346574420 | .7512916667 | .0930460612 |
| 16 | .8346728148 | 1.9296502604 | .1197585212 |
| 32 | .8346809022 | 4.3250203993 | .1343159993 |

Every quant/spike label disagreement was zero in the reported aggregates.
T=1 passes the S1 mean-loss and target-operation gate, selected without
additional tuning. It uses only about 0.10% firing activity (one step).
This is consistent with very aggressive static quantization. There is no
evidence yet of a temporal advantage or even that the retained events are
necessary. The .83466 patch score must not be compared with C2 .85273
whole-volume Dice.

## S2 rationale and design

Protocol amendment after S1, before S2 data are inspected: postpone spending
GPU time on the frozen T=1 full-volume evaluation until the whole-network
cost profile and a bias-only target input ablation are available. The S1
protocol specified full-volume follow-up after the gate; this is an explicit
intermediate falsification screen, not a retrospective change to its gate.
If stage 5 contributes negligible overall work and is input-ablation tolerant,
the 99.89% local operation reduction is not a meaningful model saving.
Keep the S1 result regardless of S2 outcome.

Check the original S1 patient-level patch deltas from its local CSV. Examine
six individual stride-one convolutions: the original second stage-5 conv,
second encoder convs at stages 0 and 1, and selected late decoder convs
(stage 3 first; stage 4 first and second). Run the same frozen C2 weights
on 12 *different* deterministically chosen development patients (excluding
S1's 12), two label-centred and one random patch each. Use the same 8 train
patients for calibration; reuse exact stage-5 scales from S1. For other
layers, use deterministic bounded activation samples and separate positive
and negative 99.9th percentiles; no validation-based calibration.

Per layer: dense analog baseline, zero input with convolution bias preserved,
and matched signed floor quantization T=1,2,4,8 (computational screen).
The screen uses the code-equivalent quantizer, not a claim of SNN execution.
The lowest T with mean paired patient patch Dice delta >= -.005, worst
patient delta >= -.03, and modeled synops/MAC < 1 is eligible only if zero
input fails either Dice threshold. These are proposed exploratory research
thresholds, not validated clinical margins. No p-values/noninferiority
claim on 12 cases.

Evaluate selected layers jointly (no additive assumption) using original
dense, same quantized model, actual signed IF event accumulation, and joint
zero-input controls. Record per-patch and patient summaries, foreground
empty-reference FP, quantitative label/logit agreement, and sum of valid
nonpadding Conv3d/ConvTranspose3d MACs across the model. The operation
accounting uses the same valid-connection convention as S1 (not FLOPs,
GPU telemetry, energy, or total hardware system cost). Unchanged layers
retain their dense MAC count. Only advance to full-volume evaluation if
joint SNN meets both Dice gates, zero-input fails either, maximum per-patch
quant/spike disagreement <= 1e-5, and estimated whole-model convolution
operation reduction >= 5%. Joint tests use the selecting sample and are
exploratory. If no candidate passes, report the negative result and consider
learned conversion/distillation rather than a wider zero-shot search.
Keep all case IDs and metrics on HPC; no patient-specific exports to GitHub.

## Execution

Run `sbatch scripts/run_c2_s2_layer_screen.sbatch` on Kelvin2.
One MI300X, 8 CPU cores, 64 GB host memory and 8-hour wall-time request
(not a measured runtime). S1 manifest and CSV are required, defaulting
to job 11294093. Checkpoint/split hashes must match before proceeding.
Output `runs/c2_s2_layer_screen/<jobid>/summary.json`, manifest, JSONL and
stdout. Syntax checks and an exhaustive small axis-count test passed
off-cluster; full PyTorch CPU and GPU checks run at job startup. 
