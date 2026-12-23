"""Extract early and delayed link probabilities for all timing objectives."""

import numpy as np

__all__ = ["ANGLE", "BASE", "FILE", "OUT", "SPLITS", "bank", "load"]
from crocoiteeuclaseopalscore16 import load
from crocoiteeuclasespinelrepair16 import FILE as BASE
from crocoiteeuclasetopaznet16 import ANGLE, FILE, MODES, OUT, SPLITS


def bank(a, ref, key):
    fields = {mode: a[key + mode + "_aux"].astype(float).reshape(-1, 50, 4) for mode in MODES}
    for x in fields.values():
        assert x.min() >= 0 and x.sum(-1).max() <= 1.000001
    pred = {k: v[:, :, 1:].sum(2) for k, v in fields.items()}
    pred.update({m: ref[key + m + "_aux"].reshape(-1, 50).astype(float) for m in ("delayed", "open", "still")})
    pred["mean"] = np.mean([pred[k] for k in ("four", "factor", "clock", "two")], 0)
    pred["blend"] = (pred["mean"] + pred["delayed"]) / 2
    return pred, fields
