"""Combine an expected team swing and an actor prior.
Reconcile nonnegative losses within current HP limits, using no future events."""

import numpy as np
import pandas as pd
from crocoiteeuclasebalancedata16 import SIDE
from crocoiteeuclasebalanceregime16 import (
    FILE,
    FIX,
    NAMES,
    OUT,
    development,
    measures,
    predictions,
    sample,
    score,
    units,
)


def allocate(hp, start, anchor, rule="water"):
    diff = anchor @ SIDE
    cap = hp.reshape(-1, 2, 5).sum(2)
    minimum = np.abs(diff)
    maximum = np.minimum(2 * cap[:, 0] - diff, 2 * cap[:, 1] + diff)
    total = np.clip(start.sum(1), minimum, maximum)
    need = np.stack([total + diff, total - diff], 1) / 2
    shape = start.reshape(-1, 2, 5)
    bounds = hp.reshape(-1, 2, 5)
    if rule == "water":
        out = shape.copy()
        for _ in range(6):
            gap = need - out.sum(2)
            free = np.where(gap[:, :, None] > 0, out < bounds, out > 0)
            out = np.clip(out + free * (gap / free.sum(2).clip(1))[:, :, None], 0, bounds)
    else:
        delta = need - shape.sum(2)
        room = np.where(delta[:, :, None] >= 0, bounds - shape, shape)
        out = shape + room * (delta / room.sum(2).clip(1e-15))[:, :, None]
    result = out.reshape(-1, 10)
    assert (result >= -1e-8).all() and (result <= hp + 1e-8).all()
    np.testing.assert_allclose(result @ SIDE, diff, atol=1e-7)
    return result


def combine(hp, pp):
    base = pp["base"]
    target = pp["medium"]
    return dict(
        base=base,
        medium=target,
        both=pp["both"],
        strong=pp["strong"],
        high=pp["high"],
        split=pp["split"],
        separate=pp["separate"],
        blend=(base + target) / 2,
        water=allocate(hp, base, target),
        scale=allocate(hp, base, target, "proportional"),
        light=allocate(hp, pp["both"], target),
        corrected=allocate(hp, base, pp["strong"]),
        extreme=allocate(hp, base, pp["maps"]),
    )


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(FIX) as f:
        q = a["q"]
        groups = units(dict(r=z["r"][a["s"]]), q, dict(all=q >= 0, projected=a["duels"] > 0))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp = combine(a["hp"], predictions(a, f, key))
            cost = {k: measures(a["actual"], v, a["project"], a[key + "combat"], a["win"]) for k, v in pp.items()}
            for ref in ("base", "medium", "strong"):
                score(rows, d, groups if ref == "base" else {"all": groups["all"]}, split, ref, cost, NAMES, ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasebalancereconcile.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
