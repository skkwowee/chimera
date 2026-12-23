"""Where is the extra differential error coming from?
Partition each cross term by opposing edge status and recorded stepping."""

import numpy as np
import pandas as pd
from crocoiteeuclasebalancescore16 import SIDE
from crocoiteeuclasecuescore16 import (
    CLOCK,
    FILE,
    GRID,
    NET,
    OUT,
    SPLITS,
    bank,
    contrasts,
    development,
    pack,
    sample,
    score,
    units,
)


def context(a, b):
    t, u, v = b["t"], b["u"], b["v"]
    x = b["x"]
    n = len(a["q"])
    step = np.zeros((n, 10), bool)
    step[t, u] = x[:, :, 11:13].any((1, 2))
    sight = np.zeros((n, 10, 10), bool)
    later = sight.copy()
    sight[t[:, None], u[:, None], v] = x[:, :, 18] > 0
    later[t[:, None], u[:, None], v] = x[:, :, [24, 30, 36]].any(2)
    noticed = sight | sight.transpose(0, 2, 1)
    forecast = (later | later.transpose(0, 2, 1)) & ~noticed
    active = step[:, :, None] | step[:, None, :]
    return step, active, noticed, forecast


def panels(a, b):
    step, active, seen, later = context(a, b)
    enemy = SIDE[:, None] != SIDE[None, :]
    both = step[:, :, None] & step[:, None, :]
    same = (~enemy) & ~np.eye(10, dtype=bool)
    parts = {"individual_step": np.eye(10, dtype=bool) & active, "individual_rest": np.eye(10, dtype=bool) & ~active}
    for name, flag in dict(own=same, now=seen & enemy, next=later & enemy, other=enemy & ~(later | seen)).items():
        for key, mask in dict(neither=~active, one=active & ~both, both=both).items():
            parts[name + "_" + key] = flag & mask
    assert np.all(np.stack(list(parts.values())).sum(0) == 1)
    return parts


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(GRID) as b, np.load(CLOCK) as c, np.load(NET) as f:
        parts = panels(a, b)
        q = a["q"]
        plan = units(dict(r=z["r"][a["s"]]), q, dict(all=q >= 0))
        for split in SPLITS:
            pp = bank(f, c, split + "_")
            costs = {}
            for k, values in pp.items():
                if k in ("static", "noprior", "quiet"):
                    continue
                err = (a["actual"] - pack(a, values.mean(0)[:, 0])) * SIDE
                mat = err[:, :, None] * err[:, None, :]
                costs[k] = np.stack([(mat * v).sum((1, 2)) for v in parts.values()], 1)
                np.testing.assert_allclose(costs[k].sum(1), err.sum(1) ** 2, atol=1e-6)
            for label, v in contrasts(costs):
                if len(label) == 1:
                    score(rows, d, plan, split, label, v, list(parts), "minus")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecuecross.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
