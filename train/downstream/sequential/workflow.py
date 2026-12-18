"""Train, freeze and replay the two adapters with a shared event encoder."""

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

import torch
from ruamel.yaml import YAML

from fm4npp.datasets.track_eligibility import primary_track_eligibility_contract
from fm4npp.models.frozen_backbone import backbone_fingerprint
from fm4npp.pretrained import resolve_backbone
from train.downstream.track_finding_contract import FINDING_METRICS_VERSION

from .candidates import SCHEMA, collect
from .data import batches, rosters
from .evaluation import Calibration, Evaluation
from .features import Prefill
from .heads import Selected, build_heads, filter_event, noise_scores, predict, training_loss
from .policy import Policy


def read_recipe(path):
    with Path(path).open() as stream:
        recipe = YAML(typ="safe").load(stream)
    required = {"backbone", "layers", "seed", "batch_size", "limits", "heads", "noise", "finder",
                "assignment_thresholds", "fit_control"}
    differences = (set(recipe) - {"catalog"}) ^ required
    if differences:
        raise ValueError(f"Missing or unknown recipe entries: {sorted(differences)}")
    if set(recipe["limits"]) - {"noise", "finder", "train", "validation", "test"}:
        raise ValueError("Unknown roster limit")
    if set(recipe["heads"]) != {"width", "ffn_dim", "dropout", "prototypes"}:
        raise ValueError("Expected width, ffn_dim, dropout and prototypes for heads")
    if type(recipe["fit_control"]) is not bool or type(recipe["seed"]) is not int:
        raise ValueError("Expected boolean fit_control and integer seed")
    heads = recipe["heads"]
    counts = (recipe["batch_size"], heads["width"], heads["ffn_dim"], heads["prototypes"])
    if any(type(value) is not int or value < 1 for value in counts):
        raise ValueError("Batch size, head dimensions and prototype count must be positive integers")
    if heads["width"] % 4 or not 0 <= heads["dropout"] < 1 or recipe["seed"] < 0:
        raise ValueError("Use a width divisible by four, dropout in [0, 1) and a nonnegative seed")
    for stage in ("noise", "finder"):
        options = recipe[stage]
        if set(options) != {"epochs", "lr", "weight_decay"}:
            raise ValueError(f"Expected epochs, lr and weight_decay for {stage}")
        if not (0 < options["lr"] < math.inf and 0 <= options["weight_decay"] < math.inf):
            raise ValueError(f"Invalid optimizer settings for {stage}")
        if type(options["epochs"]) is not int or options["epochs"] < 1:
            raise ValueError("Epochs must be a positive integer")
    thresholds = recipe["assignment_thresholds"]
    if not thresholds or not all(0 <= t <= 1 for t in thresholds):
        raise ValueError("Expected assignment thresholds in [0, 1]")
    return recipe


def dataset(root, recipe):
    plan, groups = rosters(root, recipe["seed"], recipe["limits"])
    return groups, dict(plan_id=plan, rosters={k: r.metadata() for k, r in groups.items()})


def read_run(upstream):
    root = Path(upstream)
    raw = (root / "run.json").read_bytes()
    record = json.loads(raw)
    saved = torch.load(root / "heads.pt", map_location="cpu", weights_only=True)
    if (record["schema"] != "cvt-sequential-v1"
            or hashlib.sha256(raw).hexdigest() != saved["manifest_sha256"]
            or record["track_eligibility_contract"] != primary_track_eligibility_contract()):
        raise ValueError("Run manifest and checkpoints disagree")
    return record, saved["heads"]


class Chain:
    def __init__(self, root, groups, recipe, descriptor, device, cache):
        self.root, self.groups, self.recipe = root, groups, recipe
        self.device = torch.device(device)
        layers = recipe["layers"]
        self.prefill = Prefill(descriptor, layers, self.device, cache)
        self.noise, self.finder = build_heads(descriptor["config"]["embed_dim"], layers,
                                              recipe["heads"], self.device)
        self.heads = {"noise": self.noise, "finder": self.finder}
        if recipe["fit_control"]:
            self.heads["control"] = deepcopy(self.finder)
        self.selection = {}
        self._frozen_scores = {}

    def training_scores(self, events, states, valid):
        """Memoize only after selecting the tagger. Key by the exact prefill inputs."""
        key = self.prefill.key(events)
        if key not in self._frozen_scores:
            self._frozen_scores[key] = noise_scores(self.noise, states, valid).cpu()
        return self._frozen_scores[key].to(self.device)

    def stream(self, role, *, supervised, epoch=None):
        for events, truth in batches(
            self.root, self.groups[role], self.prefill.config, self.recipe["batch_size"],
            supervised=supervised, shuffle_seed=None if epoch is None else self.recipe["seed"] + epoch,
        ):
            states = self.prefill(events)
            valid = (events.point_ids >= 0).to(self.device)
            yield events, states, valid, truth

    def train_epoch(self, stage, optimizer, epoch):
        head = self.heads[stage].train()
        total, steps = 0., 0
        role = "noise" if stage == "noise" else "finder"
        for events, states, valid, truth in self.stream(role, supervised=True, epoch=epoch):
            if stage == "finder":
                scores = self.training_scores(events, states, valid)
                selected = filter_event(states, valid, scores, self.selection["noise"]["threshold"])
            else:
                selected = Selected.full(states, valid)
            if not selected.valid.numel():
                continue
            optimizer.zero_grad(set_to_none=True)
            loss = training_loss(stage, head, selected, truth.to(self.device))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite {stage} loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach().item()
            steps += 1
        if not steps:
            raise ValueError(f"No usable {stage} training rows")
        return dict(steps=steps, mean_batch_loss=total / steps)

    @torch.no_grad()
    def validate(self, stage, retention):
        self.heads[stage].eval()
        if stage == "noise":
            calibration = Calibration()
            for _, states, valid, truth in self.stream("validation", supervised=True):
                calibration.add(truth, noise_scores(self.noise, states, valid))
            summary = calibration.summary(retention)
            if summary["noise_rejection"] is None:
                raise ValueError("Noise selection needs validation background clusters")
            return summary["noise_rejection"], summary
        evaluation = Evaluation(self.recipe["assignment_thresholds"])
        for events, states, valid, truth in self.stream("validation", supervised=True):
            if stage == "control":
                scores = torch.zeros_like(valid, dtype=torch.float32)
            else:
                scores = self.training_scores(events, states, valid)
            pred = predict(self.heads[stage], states, valid, scores, self.selection["noise"]["threshold"])
            evaluation.add(events, truth, pred)
        grid = list(evaluation.summaries())
        best = max(grid, key=lambda row: row["mc_track_dice_mean"])
        return best["mc_track_dice_mean"], dict(
            assignment_threshold=best["assignment_threshold"],
            grid=[{k: row[k] for k in ("assignment_threshold", "mc_track_dice_mean",
                                       "matched_track_f1_global")} for row in grid])

    def fit_stage(self, stage, retention):
        role = "noise" if stage == "noise" else "finder"
        settings = self.recipe[role]
        head = self.heads[stage]
        # Pair initialization, dropout seed and batch schedule for both finders.
        torch.manual_seed(self.recipe["seed"] + int(role == "finder"))
        optimizer = torch.optim.AdamW((p for p in head.parameters() if p.requires_grad),
                                      lr=settings["lr"], weight_decay=settings["weight_decay"])
        history = []
        high = -math.inf
        for epoch in range(1, settings["epochs"] + 1):
            training = self.train_epoch(stage, optimizer, epoch)
            score, summary = self.validate(stage, retention)
            history.append(dict(epoch=epoch, **training, **summary))
            print(f"{stage} epoch {epoch}  loss {training['mean_batch_loss']:.5g}  "
                  f"validation {score:.5g}", flush=True)
            if not math.isfinite(score):
                raise FloatingPointError(f"Nonfinite {stage} validation score")
            if score > high:
                high = score
                self.selection[stage] = dict(epoch=epoch, **summary)
                best = deepcopy(head.state_dict())
        head.load_state_dict(best)
        head.requires_grad_(False).eval()
        return history

    @torch.no_grad()
    def calibrate(self, retentions):
        """Additional operating points use only validation and the selected tagger."""
        if not retentions:
            return
        calibration = Calibration()
        for events, states, valid, truth in self.stream("validation", supervised=True):
            calibration.add(truth, self.training_scores(events, states, valid))
        self.selection["noise"]["calibrations"] = [calibration.summary(r) for r in retentions]

    def decision(self, policy):
        decision = policy.resolve(self.selection)
        decision["finder_sha256"] = self.record["fingerprints"][policy.stage]
        return decision

    def _predict(self, states, valid, scores, policy, decision):
        return predict(self.heads[policy.stage], states, valid, scores, decision["noise_threshold"],
                       placement=decision["placement"])

    @torch.no_grad()
    def evaluate(self, role, policy=None):
        """Default to the original paired comparison. An explicit policy scores just that path."""
        policies = {"filtered": Policy(), "cut_disabled": Policy(placement="off")}
        if "control" in self.heads:
            policies["control"] = Policy("unfiltered")
        if policy is not None:
            policies = {"selected": policy}
        decisions = {k: self.decision(v) for k, v in policies.items()}
        evaluations = {k: Evaluation([v["assignment_threshold"]], min_clusters=v["min_clusters"])
                       for k, v in decisions.items()}
        calibration = Calibration()
        for events, states, valid, truth in self.stream(role, supervised=True):
            scores = noise_scores(self.noise, states, valid)
            calibration.add(truth, scores)
            for name, evaluation in evaluations.items():
                pred = self._predict(states, valid, scores, policies[name], decisions[name])
                evaluation.add(events, truth, pred)
        point = next(iter(decisions.values()))
        # The standalone tagger diagnostic uses the training point when the filter is off.
        if point["placement"] == "off":
            point = Policy().resolve(self.selection)
        return dict(split=role, finding_metrics_version=FINDING_METRICS_VERSION,
                    track_eligibility_contract=primary_track_eligibility_contract(), decisions=decisions,
                    noise=calibration.summary(point["retention"], threshold=point["noise_threshold"]),
                    **{k: next(v.summaries()) for k, v in evaluations.items()})

    def predictions(self, role, policy=Policy()):
        if role not in ("train", "validation", "test"):
            raise ValueError("Upstream fit sources cannot be exported")
        decision = self.decision(policy)
        for events, states, valid, _ in self.stream(role, supervised=False):
            scores = noise_scores(self.noise, states, valid)
            yield events, self._predict(states, valid, scores, policy, decision)

    def candidates(self, role, policy=Policy()):
        if role not in ("train", "validation", "test"):
            raise ValueError("Upstream fit sources cannot be exported")
        record = self.record
        metadata = dict(schema=SCHEMA, split=role, **record["dataset"],
                        backbone_sha256=record["backbone"]["sha256"],
                        noise_sha256=record["fingerprints"]["noise"],
                        fingerprints=record["fingerprints"], **self.decision(policy),
                        assignment_option=2, layers=self.recipe["layers"],
                        prototypes=self.recipe["heads"]["prototypes"],
                        selection=self.selection, track_eligibility_contract=primary_track_eligibility_contract(),
                        feature_policy=self.prefill.policy, batch_size=self.recipe["batch_size"],
                        seed=self.recipe["seed"])
        return collect(metadata, self.groups[role], self.predictions(role, policy))

    def restore(self, stage, record, states):
        head = self.heads[stage]
        head.load_state_dict(states[stage])
        if backbone_fingerprint(head) != record["fingerprints"][stage]:
            raise ValueError(f"{stage} checkpoint fingerprint mismatch")
        head.requires_grad_(False).eval()
        self.selection[stage] = record["selection"][stage]


def fit(config, data_root, output, *, device, retention=.99, cache=None, noise_run=None,
        catalog=None, backbone_root=None, backbone=None, calibrate_retention=()):
    if not 0 < retention <= 1 or any(not 0 < r <= 1 for r in calibrate_retention):
        raise ValueError("Signal retention must lie in (0, 1]")
    recipe = read_recipe(config)
    if backbone is not None:
        recipe["backbone"] = backbone
    torch.manual_seed(recipe["seed"])
    if catalog is None and "catalog" in recipe:
        catalog = Path(config).parent / recipe["catalog"]
    descriptor = resolve_backbone(recipe["backbone"], catalog=catalog, root=backbone_root)
    groups, identity = dataset(data_root, recipe)
    chain = Chain(data_root, groups, recipe, descriptor, device, cache)
    history = {}
    noise_origin = None
    if noise_run:
        previous, weights = read_run(noise_run)
        if (previous["dataset"] != identity or previous["backbone"]["sha256"] != descriptor["sha256"]
                or previous["backbone"]["config"] != descriptor["config"]
                or any(previous["recipe"][key] != recipe[key] for key in ("layers", "heads", "batch_size"))):
            raise ValueError("Incompatible noise run or source groups")
        chain.restore("noise", previous, weights)
        noise_origin = previous.get("noise_origin") or dict(
            optimizer=previous["recipe"]["noise"], selection=previous["selection"]["noise"],
            fingerprint=previous["fingerprints"]["noise"])
        history["noise"] = previous["history"]["noise"]
        _, calibration = chain.validate("noise", retention)
        chain.selection["noise"] = dict(epoch=chain.selection["noise"]["epoch"], **calibration)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for stage in chain.heads:
        if stage not in chain.selection:
            history[stage] = chain.fit_stage(stage, retention)
    chain.calibrate(sorted(set(calibrate_retention) - {retention}))
    chain._frozen_scores.clear()
    chain.record = dict(schema="cvt-sequential-v1", dataset=identity, recipe=recipe, noise_origin=noise_origin,
                        backbone=descriptor, feature_policy=chain.prefill.policy,
                        track_eligibility_contract=primary_track_eligibility_contract(),
                        selection=chain.selection, history=history,
                        fingerprints={k: backbone_fingerprint(h) for k, h in chain.heads.items()})
    chain.record["validation"] = chain.evaluate("validation")
    raw = json.dumps(chain.record, indent=2, allow_nan=False).encode()
    torch.save(dict(manifest_sha256=hashlib.sha256(raw).hexdigest(),
                    heads={k: h.state_dict() for k, h in chain.heads.items()}), output / "heads.pt")
    (output / "run.json").write_bytes(raw)
    return chain


def load(upstream, data_root, *, device, cache=None, checkpoint=None):
    record, states = read_run(upstream)
    groups, identity = dataset(data_root, record["recipe"])
    if identity != record["dataset"]:
        raise ValueError("Dataset plan or source roster mismatch")
    descriptor = dict(record["backbone"])
    if checkpoint:
        descriptor["checkpoint"] = str(checkpoint)
    chain = Chain(data_root, groups, record["recipe"], descriptor, device, cache)
    for stage in chain.heads:
        chain.restore(stage, record, states)
    chain.record = record
    return chain
