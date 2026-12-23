"""Price the same attack and support histories with and without the tactical stage."""

import numpy as np
import pandas as pd
from crocoiteeuclasereedscore16 import (
    NAMES,
    OUT,
    TAIL,
    adjust,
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
from crocoiteeuclasetalcfit16 import MODES, SPLITS, cache, load, path


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    site = spread()
    with np.load(path("data")) as f:
        a = dict(f)
    with (
        np.load(cache("fit")) as f,
        np.load(cache("direct")) as direct,
        np.load(old("gradient")) as g,
        np.load(TAIL) as tail,
        np.load(file("direct")) as hp,
    ):
        for split in SPLITS:
            tmp, keep = matched(b, a, split, 32)
            t = table(tmp, a, split, site)
            initial, prior = baseline(g[split] * 1.025, 32)
            ref = integrate(t, prior)
            anchor = shift(tail[split + "_finish"], ref, integrate(t, initial), 1)
            health = shift(anchor, hp[split + "_32_health"], hp[split + "_32_old"], 0.5)
            groups = units(dict(r=ids), r, dict(all=keep, clean=keep & ~a["32_damage"].any(1)))
            values = {}
            for tag in MODES:
                last = f"{split}_32_{tag}"
                start = f"{split}_0_{tag}"
                p = adjust(prior, f[last], f[start], 0.5)
                side = dict(variants(prior, p, a["live"]))["side"]
                tac = shift(health, integrate(t, side), ref, 1)
                route = shift(anchor, direct[last], direct[start], 0.5)
                values[tag] = np.c_[
                    costs(a, p),
                    losses(b["win"], tac),
                    losses(b["win"], route),
                    losses(b["win"], (route + tac) / 2),
                    (b["win"] - route) ** 2 - (b["win"] - tac) ** 2,
                ]
            for tag in ("real", "base"):
                score(
                    rows,
                    d,
                    groups,
                    split,
                    "pressure",
                    values,
                    NAMES + ["tactical", "logt", "direct", "logd", "blend", "logb", "gap"],
                    tag,
                )
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasetalcpressure.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
