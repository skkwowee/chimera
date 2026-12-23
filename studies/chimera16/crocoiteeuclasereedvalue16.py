"""Allow different win values for teammates rather than just the landmark shooter."""

import numpy as np
import pandas as pd
from crocoiteeuclaselarchprice16 import prices
from crocoiteeuclasepearlvalue16 import ITEMS, ROUTE
from crocoiteeuclasereedscore16 import (
    CLOCKS,
    OUT,
    SPLITS,
    TAIL,
    baseline,
    file,
    integrate,
    load,
    losses,
    matched,
    old,
    path,
    score,
    shift,
    spread,
    table,
    units,
    update,
)
from crocoiteeuclasereedside16 import variants


def context(a, h):
    x = a[str(h) + "_base"]
    alive = a["live"]
    i = np.arange(10)
    with np.load(ITEMS) as f:
        inv = f["inv"][:, 1].astype(float)
    with np.load(ROUTE) as f:
        site = f["now"][..., 0].astype(float)
    support = x[:, :, 11]
    carrier = inv[:, :, 0]
    kit = np.dstack(
        [
            x[:, :, [3, 4, 5, 6, 9, 10, 11, 12, 14]],
            inv[:, :, 1:6].sum(2) / 3,
            inv[:, :, 6:10].sum(2),
            inv[:, :, 10],
            carrier,
            carrier * (1 - support),
            site.max(2),
            site.sum(2),
        ]
    )
    team = alive[:, None, :] & (i[:, None] // 5 == i // 5)
    avg = team @ kit / team.sum(2, keepdims=True).clip(1)
    delta = (kit - avg) * alive[:, :, None] * np.where(i < 5, -1, 1)[None, :, None]
    assert np.isfinite(delta).all()
    ct = np.broadcast_to(i >= 5, alive.shape)
    back = a["killer"][:, None] == i
    feat = np.dstack([ct, ~ct, back & ct, back & ~ct, delta])
    return np.concatenate([feat, np.zeros((len(x), 1, feat.shape[-1]))], 1)


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    site = spread()
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(file("net")) as f, np.load(old("gradient")) as g, np.load(TAIL) as tail:
        for h in CLOCKS:
            cases = context(a, h)
            observed = (cases[:, :10] * a["y"][:, :, None]).sum(1)
            for split in SPLITS:
                tmp, keep = matched(b, a, split, h)
                simple = table(tmp, a, split, site)
                full = prices(tmp, split, site, observed, cases)
                initial, prior = baseline(g[split] * 1.025, h)
                p = update(f, split, h, prior)["new"]
                mist = tail[split + "_finish"]
                dist = dict(variants(prior, p, a["live"]))
                pred = {}
                for key, price in (("simple", simple), ("rich", full)):
                    for tag in ("prior", "side", "who", "wrongwithin", "all"):
                        pred[key + "_" + tag] = shift(mist, integrate(price, dist[tag]), integrate(price, initial), 1)
                # Hold the side update constant and only transfer within-side changes.
                for tag in ("who", "wrongwithin"):
                    pred[tag] = shift(pred["simple_side"], integrate(full, dist[tag]), integrate(full, dist["side"]), 1)
                groups = units(dict(r=ids), r, dict(all=keep))
                values = {name: losses(b["win"], v) for name, v in pred.items()}
                for target in ("simple_side", "rich_side", "who"):
                    score(rows, d, groups, split, "tick" + str(h), values, ["win", "log"], target)
                print(h, split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasereedvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
