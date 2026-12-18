"""Portable selected heads and checked, self-contained decoder bundles."""
import hashlib
import json

import torch

from .features import atomic_save
from .model import COLUMNS, TARGETS, HeadSpec, MomentumHead, predict

FORMAT = "clas12-momentum-v1"
UNITS = {"xyz": "cm", "momentum": "GeV/c", "angles": "rad"}
SELECTION = {"magnitude": "p_mae_mev", "polar": "theta_mae_deg",
             "azimuth": "phi_mae_deg", "shared": "vector_mae_mev"}


def digest(meta, state):
    h = hashlib.sha256(json.dumps(meta, sort_keys=True, allow_nan=False).encode())
    for key, tensor in sorted(state.items()):
        array = tensor.detach().cpu().contiguous().numpy()
        h.update(str((key, array.shape, array.dtype.str)).encode())
        h.update(array)
    return h.hexdigest()


def columns(role, target):
    names = [target, "local_dphi", "eta"]
    return names if role == "shared" else [names[COLUMNS[role]]]


def selected(head, run, step, score):
    state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    meta = dict(run, units=UNITS, columns=columns(head.spec.role, run["target"]),
                step=step, metric=SELECTION[head.spec.role], score=score)
    return dict(meta=meta, state=state, sha256=digest(meta, state))


def restore(record, role, contract, device):
    meta, state = record["meta"], record["state"]
    if digest(meta, state) != record["sha256"]:
        raise ValueError("Selected head digest mismatch")
    if meta["format"] != FORMAT or meta["units"] != UNITS or meta["encoder"] != contract:
        raise ValueError("Incompatible momentum head or encoder context")
    spec = HeadSpec(**meta["spec"])
    if spec.role != role or meta["metric"] != SELECTION[role]:
        raise ValueError(f"Expected a selected {role} head")
    if meta["target"] not in TARGETS or not all(torch.isfinite(t).all() for t in state.values()):
        raise ValueError("Invalid target or nonfinite weights")
    if meta["columns"] != columns(role, meta["target"]):
        raise ValueError("Incompatible momentum target columns")
    if not (state["scale"] > 0).all():
        raise ValueError("Expected positive target scales")
    head = MomentumHead(spec, contract)
    head.load_state_dict(state, strict=True)
    return head.to(device).requires_grad_(False).eval()


def validate(records, contract, device):
    if set(records) not in (set(COLUMNS), {"shared"}):
        raise ValueError("Supply magnitude, polar and azimuth together or one shared head")
    heads = {role: restore(record, role, contract, device) for role, record in records.items()}
    primary = records["shared" if "shared" in records else "magnitude"]["meta"]
    if any(r["meta"]["roster"] != primary["roster"] for r in records.values()):
        raise ValueError("Heads were selected on different rosters")
    if "polar" in records and primary["target"] != "logp":
        if primary["polar_sha256"] != records["polar"]["sha256"]:
            raise ValueError("Magnitude selection used a different polar head. Refit with the chosen polar head.")
    return heads, primary["target"]


def assemble(paths, output):
    records = {k: torch.load(v, map_location="cpu", weights_only=True) for k, v in paths.items()}
    if not records:
        raise ValueError("No heads supplied")
    contract = next(iter(records.values()))["meta"]["encoder"]
    validate(records, contract, "cpu")
    atomic_save(dict(format=FORMAT, heads=records), output)


def load_bundle(path, encoder):
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if bundle["format"] != FORMAT:
        raise ValueError("Unsupported momentum bundle")
    return validate(bundle["heads"], encoder.contract, encoder.device)


def reconstruct(path, encoder, tracks, cache=None):
    heads, target = load_bundle(path, encoder)
    result = predict(heads, encoder.prefill(tracks, cache), target)
    return {"keys": tracks.keys, **{k: v.cpu().numpy() for k, v in result.items()}}
