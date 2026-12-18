# Sequential CVT noise tagging and track finding

The tagger scores the complete event. The finder trains on the clusters that
pass the frozen tagger's cut. Each adapter learns its own mixture of the same
frozen, full-event residuals. Only the retained rows reach the finder. Their
embeddings still contain the original event context.

## Fit and export

Use the [team environment](../../SETUP.md) from the repository root. Set
`CVT` to a published `cvt-clusters-h5-v2` directory, `M4_DIR` to the directory
containing the trusted `m4_best.tar` checkpoint, `RUN` to a run directory
and `SCRATCH` to an optional local cache directory. Each command creates a
new output directory and refuses to overwrite an existing one.

```bash
CHAIN=scripts/configs/sequential_tracking.yaml

python -m train.downstream.sequential fit-finder \
  --config "$CHAIN" --backbone-root "$M4_DIR" --data-root "$CVT" \
  --retention 0.99 --output "$RUN/upstream" --cache "$SCRATCH"

python -m train.downstream.sequential export-candidates \
  --upstream "$RUN/upstream" --data-root "$CVT" --splits train validation \
  --output "$RUN/candidates"

python -m train.downstream.sequential evaluate \
  --upstream "$RUN/upstream" --data-root "$CVT" --split test \
  --output "$RUN/held-out"
```

The [starting recipe](../../scripts/configs/sequential_tracking.yaml) uses
a [dedicated catalog](../../scripts/configs/sequential_backbones.yaml) for
the 150,000-update θ k=1 M4. The catalog pins its SHA-256 and input settings.
Campaign 5 M4 has a different fingerprint and k=5. Use `--catalog` to override
the recipe's catalog path. Catalog paths in a recipe resolve relative to that
recipe. Backbone locations resolve through the [usual catalog rules](../PRETRAINED_BACKBONES.md).
The Mamba3 recipe requires a compatible CUDA environment. Its training
budgets and optimization settings are starting values for experiments.

Keep `upstream/run.json`, `upstream/heads.pt` and the matching backbone.
The JSON includes the selected epochs, thresholds, configuration, source
groups, roster digests, model fingerprints, validation history and paired
metrics. Loading verifies the manifest, model weights and data identities.
Use `--checkpoint PATH` on export or evaluation to relocate the backbone.

## Which examples go where

Training needs at least three distinct train sources. The seed permutes the
sorted source IDs and divides them into three approximately equal groups.
Each role samples events uniformly without replacement up to its limit.
Remove a limit to use every event in that group. The order of whole batches
changes between epochs while batch membership stays fixed for cache reuse.

| Role | Published split | Use |
| --- | --- | --- |
| `noise` | train | Fit the tagger on full events |
| `finder` | train | Fit the finder on predicted masks and the paired control on all rows |
| `train` | train | Export candidates for downstream training on sources unseen by either stage |
| `validation` | validation | Select both checkpoints and calibrate both cuts |
| `test` | test | Report frozen results only when explicitly requested |

Roster checks read event identities across available splits and reject
duplicate events and shared sources. Training reads no test features or
labels. Validation is shared across stages. Use the held-out test for final
comparisons. The source split trades training volume for out-of-sample
predictions. This implementation uses one model pair per run.

## Decisions and comparison

1. Count [eligible primary tracks](../../docs/evaluation/primary_mc_min4_v1.md)
   on complete events before serialization. A segment with at least four
   owned clusters is signal. The native attention tagger uses binary
   cross-entropy with noise class 1.
2. Choose the validation threshold that retains at least the requested
   fraction of pooled signal clusters. Keep ties. Select the tagger epoch
   with the highest noise rejection at that retention. Freeze it. To reuse
   an existing sequential tagger, add `--noise-run "$RUN/upstream"` to
   another fit with a fresh output directory. This checks the rosters,
   backbone, heads, batch size and layer selection, recalibrates the cut on
   validation and trains the finder again.
3. Gather the retained rows in their existing order. Project full-event
   labels onto those rows for signal-only Hungarian supervision. A
   four-cluster track reduced to three still supplies a three-row target.
   Fully rejected events bypass the decoder and remain in evaluation and
   export. No adapter activations or truth labels enter the next model.
4. Use the native option 2 assignment score, mask probability times class
   probability for queries classified as tracks. Select the finder epoch
   and assignment threshold jointly by validation mean MC track Dice,
   counting missed tracks as zero. Ties favor the first epoch and then
   the first listed threshold. Assignment requires a score strictly above
   the finder threshold.

All reconstruction metrics use original complete events, including rejected
rows. In `run.json` under `validation`, compare `filtered` with
`cut_disabled` for the same finder and assignment threshold. With
`fit_control: true`, `control` is a separately trained unfiltered finder
with the same initialization, source group and epoch budget, selected on
its own validation results. The report includes MC track Dice, pooled hit
purity and completeness, accepted-track efficiency and F1, empty events and
four-cluster tracks losing rows. The accepted-track metrics use the existing
IoU, purity and efficiency cuts. Reported background includes all ineligible
rows. Provenance-specific metrics stay undefined without verified origins.

## Read the handoff

```python
from train.downstream.sequential.candidates import Candidates

rows = Candidates.load("run/candidates/train.npz", expected={"split": "train"})
i = 0
event_key = (rows.metadata["plan_id"], rows.metadata["split"],
             int(rows.source_id[i]), int(rows.original_ordinal[i]))
members = rows.members(i)  # event-local query ID -> original cluster row IDs
```

Pass expected `plan_id`, `backbone_sha256`, `noise_sha256` and
`finder_sha256` alongside `split` to check a specific run. In Python,
`train.downstream.sequential.workflow.load(upstream, data_root, device="cuda").candidates("train")`
returns the same object directly. For a batch stream, use the loaded
chain's `predictions("train")` method.

The `cvt-sequential-candidates-v1` NPZ contains JSON metadata and numeric
arrays readable with `allow_pickle=False`. `source_event_index` indexes the
published split. `offsets[i:i+2]` delimit the event in the following columns.

| Column | Meaning |
| --- | --- |
| `point_ids` | Original event-local row in `clusters.xyz`, including rejected rows |
| `noise_score`, `keep` | Noise probability and retained decision |
| `candidate_id` | Disjoint event-local membership, with −1 for no assignment |
| `assignment_score` | Winning score before thresholding, zero for rejected rows or no eligible query |

An empty event has equal consecutive offsets. For unassigned retained rows
`keep` is true. Join supervision separately using event identity and
`point_ids`. Export needs only event identities and measured xyz coordinates.

## Disposable features and verification

Omit `--cache` for live encoding, use `--cache memory` for host RAM, or
provide a local directory for reusable scratch files. One forward per full
batch supplies both heads at inference. Live training recomputes features on
each visit. The cache stores only valid, selected residuals in FP32. With
12 layers of width 512, allow 24 KiB per cluster plus overhead. The key covers
the model, layer order, precision, device, padding, event keys, original row
IDs and ordered inputs. Changing the cut can reuse these features. The
selected tagger's scores are held in memory only during finder fitting.

Sequences are right padded to a multiple of 128 for the backbone. Events are
never split or truncated. The CPU tests use a small causal Transformer,
including events longer than 128, and exercise training, strict reload,
candidate export without MC columns, cache removal and all-kept parity.

```bash
OMP_NUM_THREADS=1 python -m unittest train.downstream.tests.test_sequential
```
