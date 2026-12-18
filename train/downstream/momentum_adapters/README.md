# Standalone momentum adapters

Use this workflow for isolated tracks from the CVT. Each track is encoded on
its own. All heads read the same frozen features. The [Cartesian workflow](../MOMENTUM.md)
remains available through `train_track_regression.py`.

## Run on CPU

From the repository root in the [project environment](../../../SETUP.md), choose
a new output directory. These commands create synthetic tracks and a tiny frozen
Transformer, train three updates per head, assemble the selected weights and
reconstruct unlabeled tracks. They require no detector data or external weights.

```bash
export OMP_NUM_THREADS=1
module=train.downstream.momentum_adapters
python -m "$module" demo --output /tmp/momentum-demo
python -m "$module" demo --recipe S0750 --adapter-only --output /tmp/momentum-shared
python -m unittest train.downstream.tests.test_momentum_adapters -v
```

## Work on a single head

The following example replaces the azimuth head. It can be run directly after
the first demo. Use the same training and validation files in the same row order.

```bash
module=train.downstream.momentum_adapters
d=/tmp/momentum-demo
echo '{"azimuth": {"width": 32, "hidden": 80, "dropout": 0.1}}' > "$d/architecture.json"
python -m "$module" train --head azimuth --architecture "$d/architecture.json" \
  --checkpoint "$d/encoder.pt" --train "$d/train.npz" --validation "$d/validation.npz" \
  --steps 3 --warmup 1 --batch-size 6 --output "$d/alt"
python -m "$module" assemble --polar "$d/polar.pt" --azimuth "$d/alt/azimuth.pt" \
  --magnitude "$d/magnitude.pt" --output "$d/alt/bundle.pt"
python -m "$module" evaluate --checkpoint "$d/encoder.pt" --bundle "$d/alt/bundle.pt" \
  --tracks "$d/test.npz" --output "$d/alt/predictions.npz"
```

- Use `--head polar` to train the η head. Use `--head magnitude --polar path/to/polar.pt`
  for the inverse-pT or log-pT head. The magnitude loss uses truth pT. Selection
  uses validation **p** MAE with the chosen polar predictions, via p = pT / sin θ.
  Changing that polar checkpoint requires refitting magnitude here. Only the
  selected and latest weights are retained. The `logp` target has no polar dependency.
- Run each variant in its own output directory. In a full P0750 fit the polar and
  azimuth heads are independent, and polar selection precedes magnitude selection.
  `--head all` is the default and writes `bundle.pt` automatically.
- For a fully shared decoder use `--recipe S0750`. A separate `--head shared` fit
  can be assembled with `assemble --shared path/to/shared.pt --output bundle.pt`.
- The JSON override keys correspond to the roles of the chosen recipe. Each accepts
  an even projection `width`, decoder `hidden` size and `dropout`. Use `--beta` for
  smooth-L1 transitions and `--physical-weight` for the native momentum loss.
  Use `--target invpt` (default), `logpt` or `logp`.

## Train on published CVT data

Set `CVT_ROOT` to one published v2 cluster directory and `CLAS12_PRETRAINED_ROOT`
to the directory containing the trusted backbone checkpoints. The
[catalog](../../../scripts/configs/momentum_backbones.yaml) pins SHA-256 and
theta k=1 settings for M3 and M4. Use the project's Mamba3 CUDA environment.
The example limits the number of **events** in manifest order. Omit `--events`
to read a whole split if it fits in memory. Keep test data out of selection.

```bash
module=train.downstream.momentum_adapters
backbone=theta_k1_m4_20261216
mkdir -p work
for split in train validation test; do
  python -m "$module" prepare --root "$CVT_ROOT" --split "$split" \
    --events 512 --output "work/$split.npz"
done
python -m "$module" train --backbone "$backbone" --recipe P0750 \
  --train work/train.npz --validation work/validation.npz \
  --cache work/cache --output work/run --steps 50 --warmup 5 --validate-every 10
python -m "$module" evaluate --backbone "$backbone" --bundle work/run/bundle.pt \
  --tracks work/test.npz --output work/test-predictions.npz
```

For M3 use `theta_k1_m3_20261216`. Pass `--adapter-only` to both train and
evaluate to use only the frozen input embedding. This still requires the matching
encoder checkpoint. `--backbone-root` overrides the environment variable.
`--checkpoint` accepts a trusted, self-describing pretraining checkpoint.
The project backbone loader deserializes trusted Python checkpoint files.

### Data contract

[Tracks](tracks.py) reads an NPZ with these arrays. A caller can provide arbitrary
cluster groups for inference. Matching predicted groups to truth and collecting
features from an event-level finder are separate tasks.

| Array | Shape | Meaning |
| --- | --- | --- |
| `keys` | N × 5 | Integer event row, source ID, original ordinal, particle ID, segment ID. For unlabeled groups use a placeholder particle ID and a unique group ID per event. |
| `offsets` | N + 1 | Integer boundaries into the packed rows, from 0 through M. Each group has 1–128 clusters. |
| `xyz` | M × 3 | Measured cluster centers in cm. |
| `layer` | M | Integer slots 0–5 for detector 2 and 6–11 for detector 1. |
| `cluster_ids` | M | Original event-local cluster rows. Missing IDs default to packed row numbers. |
| `truth` | N × 3 | Optional observed Cartesian momentum in GeV/c, required to fit and select. |

Existing compact cohorts with `events` and `tracks` can supply keys through
their event-row references. The reader uses all supplied rows. Apply any
campaign-specific roster, exclusions or validation cuts before training.
`prepare` retains segments with at least four owned clusters in the complete
event, joins a unique primary TID to observed momentum and skips unavailable
or invalid targets. Use the same publication for both splits. The overlap guard
checks source ID and original ordinal within that namespace.

### Features, selection and replay

[Encoder.prefill](features.py) uses radius then calibrated band/Hilbert ordering,
a 128 × 128 contextual launch shape and RMS-normalized accumulated states. The
packed fp16 bank stores width before depth. Each head learns its own mixture
over depth. The embedding-only path bypasses the sequence model. Masked cluster
attention and per-layer means feed the decoder with 12 sets of geometry values
(scaled η, normalized radius, local sine and cosine, occupancy and log count).
The azimuth anchor is the direction of summed layer centers in slots
0–5, 7, 8 and 10, falling back to all slots for a vanishing sum.

The bank lives on the selected device. Budget approximately 12 KiB per M4
cluster for the mixed tokens. `--cache` optionally stores this bank on disk for
reuse across invocations. The key covers ordered inputs, encoder and runtime.
Caches contain no labels and can be discarded at any time between runs.

| Recipe or role | Projection / hidden | Validation selection |
| --- | --- | --- |
| P0750 polar | 112 / 140 | θ MAE |
| P0750 azimuth | 16 / 60 | wrapped φ MAE |
| P0750 magnitude | 112 / 140 | p MAE |
| S0750 shared | 148 / 264 | mean Euclidean vector error |

Defaults are seed 43, 30,000 AdamW updates, batch 128, peak learning rate
0.0008, 256 warmup steps and cosine decay. The default validation schedule starts
at the first complete pass or the last step of a shorter fit. Set
`--validate-every` for a regular interval. Training statistics standardize
magnitude and η with a scale floor of 0.05. Local Δφ uses center 0 and scale
0.22 rad. Each standardized smooth-L1 term contributes one third, with Δφ
wrapped before scoring. Magnitude adds a smooth-L1 term in pT or p divided
by 0.45 GeV/c. The default transition is 0.2 and physical weight is 0.5.

Repeat the command with `--resume` to restart at the last validation using
`<role>.restart.pt`, including optimizer state, random state and history.
The selected `<role>.pt` files carry the settings, units, encoder contract, roster
hashes, normalization buffers, validation metric and step. Assembly checks
digests, roles, input compatibility, rosters and the polar dependency. To use a
bundle elsewhere bring the matching frozen backbone and the same encoder options.

[reconstruct](checkpoints.py) and `evaluate` return ordered keys, Cartesian
`vector`, `p`, `pt` (GeV/c), `theta`, `phi`, `anchor` (radians) and `raw`
(denormalized magnitude target, local Δφ, η). Reciprocal decoding clamps inverse
pT to [exp(−3), exp(6.5)]. Log targets are bounded to [−6.5, 3] and η to [−7, 7].
With truth, the CLI also saves the labels and reports prediction minus truth
bias, MAE, half the 16th–84th percentile span and 95th percentile absolute
error in MeV/c or degrees. Azimuth residuals wrap across ±π.
