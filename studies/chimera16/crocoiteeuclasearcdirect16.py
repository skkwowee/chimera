"""Compare the marginal rollout with direct binary regressions using pooled live-pair features."""

import numpy as np
import pandas as pd
from crocoiteeuclasearcroll16 import (
    OUT,
    SPLITS,
    conditional,
    curves,
    inputs,
    load,
    path,
    prior,
    reduce,
    score,
    sequence,
    store,
    timeline,
    truth,
    units,
    zen,
)
from crocoiteeuclasezephyrbranch16 import logitfit
from scipy.special import expit


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    label, t, valid = truth(b)
    with np.load(path("data")) as f:
        keep = f["32_valid"] & valid
        a = dict(f)
    with np.load(prior("data")) as f:
        pair = dict(f)
    with np.load(store("data")) as f:
        arc = dict(f)
    row, col = np.where(pair["mask"])
    target = reduce(np.eye(11)[label])
    rows = []
    x = inputs(pair, arc, "cue")
    # Each directed pair has the same features as the continuation model.
    strength = pair["32_lead"][:, :, 0] * (0.6 * pair["32_range"][:, :, 0] + pair["32_range"][:, :, 2]) * pair["mask"]
    ranked = np.sort(strength, axis=1)[:, -4:]
    hot = x[np.arange(len(x)), strength.argmax(1), 1:]
    hot[strength.max(1) == 0] = 0
    active = x[:, :, 1:] * pair["mask"][:, :, None]
    design = np.c_[np.ones(len(x)), active.max(1), active.sum(1) / 5, hot, ranked]
    groups = units(dict(r=ids), r, dict(all=keep))
    with np.load(prior("net")) as net, np.load(zen("precision")) as bank, np.load(store("branch")) as params:
        for split in SPLITS:
            stages = dict(curves(timeline(net, split, a), bank, split))["forward"]
            after = conditional(b, pair, row, col, split, x, params[split + "_cue"])
            pred = reduce(sequence(row, col, stages, after))
            direct = np.zeros_like(pred)
            const = np.zeros_like(pred)
            for train, test in zip(b[split + "_tr"], b[split + "_te"], strict=True):
                tr = train & keep
                const[test] = target[tr].mean(0)
                for j in range(4):
                    w = logitfit(design[tr], target[tr, j])
                    direct[test, j] = expit(design[test] @ w)
            vals = {
                k: (q - target) ** 2
                for k, q in dict(roll=pred, prior=const, direct=direct, blend=(pred + direct) / 2).items()
            }
            score(rows, d, groups, split, "binary", vals, ["second", "reply", "streak", "back"], "roll")
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasearcdirect.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
