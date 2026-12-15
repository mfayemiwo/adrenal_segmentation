# S1 signed IF bottleneck conversion pilot (15 December 2026)

S0 (job 11294081) strictly loaded the C2 checkpoint, confirmed the frozen
1095/158 split and patient-wise mean Dice 0.852726453906397 (left .8512996101,
right .8541532977, median bilateral .9016405005, 3 left and 1 right zero).
PlainConvUNet 31,196,399 unique parameters, 128^3 patches, 1.5 mm spacing,
six stages, InstanceNorm3d and LeakyReLU slope .01. Stage 5 has 320 channels
at 4^3 voxels. The encoder is also registered in the decoder object, so
the S0 decoder parameter count includes shared encoder parameters.

**Purpose:** a no-training feasibility screen. The input to the second
convolution of stage 5 is converted to positive/negative fixed-point IF
event rails; the convolution accumulates weighted spikes over T steps,
adds bias once, and then proceeds through the original norm and decoder.
The rest of C2 stays analog. This is a hybrid event-coded connection, not
a fully spiking U-Net. No new model weights.

Three arms: frozen analog, matched signed floor quantizer, and IF phase
accumulation with exactly the same count levels. T=1,2,4,8,16,32. Positive
and negative clipping scales fixed from the 99.9th percentile of nonzero
magnitudes separately, on 8 training patients (4 AMOS/4 TS) only.
Deterministic hash-selected 12 development patients, two label-centred
patches plus a random patch per patient. This intentionally uses labels
to centre diagnostic patches and is NOT full-volume inference or a valid
comparison to C2 full-volume Dice. No holdout/external data accessed.
All arms have the same patches, weights, and precision.

The quantized and IF outputs must match at the target layer (numerical
tolerance); test on synthetic inputs before data loading. Report paired
patch Dice (only reference-present gland/patch pairs, averaged by patient),
false positives for empty reference patches, spike rates, clipping,
synaptic accumulations relative to one dense convolution (valid nonpadding
connections), and quant/spike logit and label agreement. SynOps are an
operation model, not measured energy, and repeated dense GPU convolutions
do not skip work. Equality to quantization is expected by construction;
this experiment cannot prove spiking superiority or a temporal anatomy
benefit. No formal noninferiority claim on 12 diagnostic patients.

**Pilot gate:** choose lowest T with mean diagnostic patch Dice loss <= .005
versus analog AND modeled synop/MAC ratio < 1 for the converted layer,
with quantization equivalence verified. Inspect individual failures before
proceeding. If none, stop this coding scheme or propose a new one. If a
setting passes, freeze it for matched whole-volume dev158 evaluation
using identical sliding-window/TTA; then evaluate actual compute savings
and strong quantized analog baselines. The .005 pilot threshold is a
research screen, not clinically validated. No GPU energy benchmark here.

Run scripts/run_c2_spiking_bottleneck_pilot.sbatch. Outputs are local only
under runs/c2_s1_spiking_pilot/<job-id>. Do not upload patient-level data
to public GitHub.
