"""Score early and late named outcomes, tactical return and resulting side advantage."""

import numpy as np
import pandas as pd
from crocoiteeuclasereedscore16 import (
    NAMES,
    TAIL,
    baseline,
    costs,
    file,
    integrate,
    losses,
    matched,
    old,
    score,
    shift,
    spread,
    table,
    units,
)
from crocoiteeuclasereedside16 import variants
from crocoiteeuclasetalcnet16 import OUT, PANELS, SPLITS, cache, load, path


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    site = spread()
    with np.load(path("data")) as f:
        a = dict(f)
    with (
        np.load(cache("forecast")) as f,
        np.load(old("gradient")) as g,
        np.load(TAIL) as tail,
        np.load(file("direct")) as direct,
    ):
        for split in SPLITS:
            for h, m in PANELS:
                key = f"{split}_{h}_"
                k = key + str(m) + "_"
                tmp, keep = matched(b, a, split, h)
                groups = units(dict(r=ids), r, dict(all=keep))
                initial, prior = baseline(g[split] * 1.025, h)
                t = table(tmp, a, split, site)
                anchor = shift(tail[split + "_finish"], integrate(t, prior), integrate(t, initial), 1)
                hp = shift(anchor, direct[key + "health"], direct[key + "old"], 0.5)
                y = dict(a, y=a["y"] & ((a["lag"] - h) >= m)[:, None])
                early = a["y"] & ~y["y"]
                values = {}
                for name in f.files:
                    if not name.startswith(k):
                        continue
                    e, l = f[name].astype(float).transpose(1, 0, 2)
                    p = e + l
                    joint = ((early - e) ** 2 + (y["y"] - l) ** 2).sum(1) + (p.sum(1) - a["y"].sum(1)) ** 2
                    side = dict(variants(prior, p, a["live"]))["side"]
                    win = shift(hp, integrate(t, side), integrate(t, prior), 1)
                    values[name[len(k) :]] = np.c_[costs(y, l), joint, costs(a, p)[:, [0, 2]], losses(b["win"], win)]
                for target in ("dosemotion", "sable"):
                    score(
                        rows,
                        d,
                        groups,
                        split,
                        f"{h}plus{m}",
                        values,
                        NAMES + ["stages", "any", "reply", "win", "winlog"],
                        target,
                    )
                print(k)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasetalcscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
