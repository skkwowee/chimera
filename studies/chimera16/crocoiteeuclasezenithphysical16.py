"""World-unit aim controls against existing imminent and integrated forecasts."""

import numpy as np
import pandas as pd
from crocoiteeuclasezenithnet16 import prior, store
from crocoiteeuclasezephyrscore16 import END, OUT, SPLITS, load, loss, path, score, unit, units
from crocoiteeuclasezephyrsequence16 import timeline


def models(net, bank, split, a):
    series = timeline(net, split, a)
    old = series["clock"][0]
    yield "clock", old
    yield "race", series["race"][0]
    for key in ("speed", "now", "wrong", "lag", "forward", "react"):
        p = bank[split + "_" + key + "_64"]
        yield key, p
        yield key + "_mix", (p + old) / 2
        yield key + "_identity", unit(p) * old.sum(1, keepdims=True)
        yield key + "_timing", unit(old) * p.sum(1, keepdims=True)


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(prior("data")) as f:
        y = f["y"].astype(float)
        clear = f["32_range"][:, :, 2].any(1)
    keep = a["32_valid"] & a["ok"]
    groups = units(dict(r=ids), r, dict(all=keep, line=keep & clear, blocked=keep & ~clear))
    with np.load(store("precision")) as bank, np.load(prior("net")) as net:
        for split in SPLITS:
            vals = {k: loss(a, y, m, 64) for k, m in models(net, bank, split, a)}
            score(rows, d, groups, split, "aim", vals, END, "now")
            score(rows, d, dict(all=groups["all"]), split, "aim", vals, END, "clock")
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasezenithphysical.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
