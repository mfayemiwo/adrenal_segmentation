# C2b stopping decision and SNN backbone transition — 15 December 2026

## Evidence (investigator-supplied Kelvin2 output)
- C2b: Dataset702, ResEnc-L with per-sample Dice, same frozen 1095 train / 158 development validation split as C2.
- C2b audit SLURM job 11294059, Git ca76f0bd8798085fb80da4b739a16045b0767929, 15 Dec 2026: best and latest checkpoints exist (782 MB each); no final checkpoint or validation summary visible. Audit stopped without final metrics.
- Training log 2026-11-25 12:27:30 through 2026-11-28 12:22:08: epoch 236 completed; epoch 237 began, no completed result supplied. Investigator's grep of all Pseudo dice lines excluding the exact two-zero pattern returned nothing. The first 20 and final reported entries are both-zero. Approx. 1090 seconds/epoch.
- No full-volume C2b Dice is available. Zero patch-based pseudo-Dice is a warning of foreground prediction collapse, not proof of zero whole-volume Dice. Exact SLURM termination status not supplied. Do not attribute failure specifically to architecture or loss (both changed).
- Preserve checkpoints and logs. Do not resume C2b under unchanged settings: estimated remaining compute ~9.6 GPU-days at observed rate.

## Decision
Use frozen C2 checkpoint as reference; its recorded foreground-class mean Dice is 0.8527264539063969, patient aggregation and frozen validation membership to be audited. Stop existing refiner line according to investigator's prior handoff (strong refiners worsened routed-gland Dice by 0.044 and 0.050, patient score ~0.853 to 0.840; raw results not yet independently reviewed). No new refiner or C2b jobs.

## S0: architecture inspection
Run scripts/audit_c2_backbone.sbatch on CPU. It reconstructs the inference network using installed nnU-Net, strictly loads the trusted trained fold checkpoint, verifies frozen split and per-case summary membership, records baseline metrics and enumerates stage-level activations and module structure. No model inference or training. Outputs under runs/c2_backbone_audit/<job-id>/, plus stdout/stderr. The audit is not an SNN experiment and does not demonstrate benefit.

## Next hypothesis (proposed, not frozen)
Selective signed IF/LIF conversion within the C2 bottleneck, paired with unchanged analog inference and a matched nonspiking discretization control. Inspect actual activation/normalization/skip structure first. Calibrate only on training data. Use development data for pilot selection, preserve frozen test cohorts, and avoid claiming hardware energy from spike sparsity or GPU simulation. If conversion cannot preserve accuracy or demonstrate a spiking-specific benefit beyond the quantized control, stop or redesign under a new hypothesis. No new architecture or energy saving is yet demonstrated.
