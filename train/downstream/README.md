# Downstream adapters

Choose the downstream task.

| Task | Start here | Public training CLI |
| --- | --- | --- |
| Event-level track finding | [Track-finding guide](TRACK_FINDING.md) | `train_track_finding.py` |
| Track-level regression (momentum and vertex) | [Momentum guide](MOMENTUM.md) | `train_track_regression.py` |
| Independent and shared momentum heads | [Standalone adapters](momentum_adapters/README.md) | `python -m train.downstream.momentum_adapters` |
| Point classification (noise tagging and PID) | [Training workflow](../TRAINING_RECIPES.md) | `train_point_classification.py` |

## Attaching to a backbone

All three training CLIs accept the same options. Use underscores for the corresponding YAML keys
(`backbone_source`, `backbone_readout`, `backbone_init_seed`, `backbone_matmul_precision`).

| Training option | Behavior |
| --- | --- |
| `--backbone-source adapter_only` | Train the adapter from its own input embedding. This is the default without a checkpoint. |
| `--backbone-source checkpoint` | Load and freeze the entire backbone. This is the default with a checkpoint. Select a [catalog ID](../PRETRAINED_BACKBONES.md) with `--backbone` or provide `--pretrained_ckpt`. |
| `--backbone-source random` | Freeze a seeded backbone from the configured architecture. A supplied checkpoint can resolve the architecture and input settings. |
| `--backbone-source checkpoint_embed_random_body` | Copy the reference checkpoint's input embedder into a seeded random backbone and freeze the result. Supply a checkpoint or catalog ID. |
| `--backbone-readout layer_mixture` | Learn one softmax weight per backbone layer over its accumulated states. This is the legacy frozen default. |
| `--backbone-readout final_normalized` | Read the state immediately before the pretraining output projection. |
| `--backbone-init-seed` | Required for both random sources. The verified initialization recipes cover Mamba1 and Mamba3. |
| `--backbone-matmul-precision` | Set precision to `highest`, `high`, or `medium` during the frozen forward. Defaults to `highest` for random sources and the final normalized readout. |

The evaluator restores the attachment from the adapter checkpoint and checks the backbone
identity. Supply the reference checkpoint when needed, including its new path if it has moved.
Reference-free random controls can be evaluated with the original architecture YAML and the
adapter checkpoint. Track regression retains its per-run padding and precision controls.
Its residual-update feature mode uses layer mixing.

| Task | Evaluation CLI | Reference override |
| --- | --- | --- |
| Track finding | `eval/evaluate_track_finding.py` | `--pretrained-checkpoint` or the analysis YAML |
| Independent and shared momentum heads | `python -m train.downstream.momentum_adapters evaluate` | `--backbone` or `--checkpoint` |
| Point classification | `eval_point_classification.py` | `--pretrained_ckpt`, `--backbone` or the model YAML |
| Momentum regression | `eval/evaluate_track_regression.py` | `--pretrained-checkpoint` or the analysis YAML |
| Vertex regression | `eval_track_regression.py` | `--pretrained_ckpt`, `--backbone` or the model YAML |

For momentum, `eval_momentum_regression.py` also delegates to `eval_track_regression.py`.
When replaying a new checkpoint, omit the legacy `use_pretrained_backbone` field
from the analysis YAML to let the checkpoint select the mode.
For older checkpoints, evaluation uses the saved mode or the training run's
resolved `pretrained_ckpt` setting. A YAML path cannot turn an AdapterOnly fit
into a frozen fit. A relocated file must match the training SHA-256 when recorded.
For legacy PID and regression checkpoints without a digest, verify the file
against the original run before using the results.

The [complete worked example](../WORKED_EXAMPLE.md) uses one backbone for separate supervised
finder and momentum fits. Momentum regression receives supplied track membership.

Use [Training workflow](../TRAINING_RECIPES.md) for commands,
[Training options](TRAINING_OPTIONS.md) for controls, and
[Evaluation and plots](eval/README.md) for interpreting outputs. After a successful
single run, follow [From single runs to campaigns](campaign/GETTING_STARTED.md).

[Target statistics](TARGET_STATISTICS.md) and
[checkpoint policy](PHYSICS_CHECKPOINTS.md) describe momentum-specific contracts.
[Tuning](tuning/GETTING_STARTED.md) and [probes](probes/README.md) are optional follow-up
workflows, not prerequisites for fitting an adapter.
