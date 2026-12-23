"""Earlier calls on the full 250 ms cohort, then matched forecasts after survival to 500 ms."""

import numpy as np
import pandas as pd
from crocoiteeuclasereedscore16 import adjust
from crocoiteeuclasezephyrscore16 import (
    END,
    NAMES,
    OUT,
    SPLITS,
    baseline,
    costs,
    cumulative,
    load,
    loss,
    marginal,
    old,
    path,
    score,
    store,
    units,
)
from crocoiteeuclasezephyrsequence16 import local, timeline


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(store("data")) as f:
        y = f["y"].astype(float)
    early = units(dict(r=ids), r, dict(all=a["16_valid"] & a["ok"]))
    late = units(dict(r=ids), r, dict(all=a["16_valid"] & a["32_valid"] & a["ok"]))
    with (
        np.load(store("early")) as net,
        np.load(store("net")) as now,
        np.load(local("fit")) as fit,
        np.load(old("gradient")) as g,
    ):
        for split in SPLITS:
            full = {tag: list(cumulative(net, split, tag, (32, 64, 96, 128))) for tag in ("cue", "help")}
            for j, h in enumerate((32, 64, 96, 128)):
                vals = {k: loss(a, y, v[j], h) for k, v in full.items()}
                score(rows, d, early, split, "early" + str(h), vals, END, "help")
            _, prior = baseline(g[split] * 1.025, 16)
            s = adjust(prior, fit[split + "_16_16_dosemotion"], fit[split + "_16_0_dosemotion"], 0.5)
            v, _ = marginal(full["cue"][-1])
            vals = {k: costs(a, p) for k, p in dict(base=s, raw=v, blend=(v + s) / 2).items()}
            score(rows, d, early, split, "full", vals, NAMES, "base")
            ref = timeline(now, split, a)
            # All remaining hazards are conditional on survival through tick 32.
            stale = list(cumulative(net, split, "cue", (64, 96, 128)))
            for j, h in enumerate((64, 96, 128)):
                q = stale[j]
                v = ref["race"][j]
                vals = {
                    k: loss(a, y, m, h)
                    for k, m in dict(stale=q, current=v, clock=ref["clock"][j], mix=(v + q) / 2).items()
                }
                score(rows, d, late, split, "fresh" + str(h), vals, END, "stale")
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasezephyrfresh.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
