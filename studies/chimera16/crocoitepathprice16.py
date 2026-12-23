"""Transfer prior half-second hit counts and physical aim order to preplant trios.
Keep survivor status frozen at the miss. Use both previous orientations.
"""

import numpy as np
import pandas as pd
from crocoitefirenet16 import k as events
from crocoiteorderalert16 import OLD, development, endpoints, g, labels, local, m, order, plans, read
from crocoiteorderprice16 import LAW, coupling, ingredients, orient, predict
from crocoitepathaim16 import FILE
from crocoitepathhp16 import history


def injury(z, bank):
    i = bank["ix"]
    now = (100 * z["r"][i, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][i, None]
    log = events.events()["take"]
    mask = z["live"][i]
    slot = np.arange(10)[None, :]
    side = slot // 5 == bank["player"][:, None] // 5
    actor = slot == bank["player"][:, None]
    helper = slot == bank["helper"][:, None]
    rival = slot == bank["rival"][:, None]
    pos = np.searchsorted(log, now, side="left") - 1
    lag = np.where(pos >= 0, now - log[pos.clip(0)] - 1, 999).clip(0, 999)
    hist = history(dict(r=z["r"][i], t=z["t"][i]), dict(take1=lag))
    v = mask * hist["nhit"] * (2 * side - 1)
    roles = np.stack([actor, helper, rival, side & ~actor & ~helper, ~side & ~rival], 2)
    assert np.all(roles.sum(2) == 1)
    return dict(
        recent=v.sum(1)[:, None],
        stale=(mask * hist["oldhits"] * (2 * side - 1)).sum(1)[:, None],
        roles=(v[:, :, None] * roles).sum(1),
        sides=np.c_[(v * side).sum(1), (v * ~side).sum(1)],
    )


def main():
    z, _, bank = read(FILE)
    b = local(z, bank)
    d = development()[0]
    units = plans(b, bank)
    bins, _, a, h = labels(z, bank)
    target = order(a, h)
    signed, y, delta = ingredients(z, bank)
    x = orient(z, bank, signed)
    features = injury(z, bank)
    timing = np.c_[endpoints(np.eye(10))[:, :2], np.eye(10)[:, 5:]]
    rows = []
    with np.load(LAW) as f, np.load(OLD) as old:
        for key in ("r", "t", "u"):
            np.testing.assert_array_equal(f[key], z[key])
        for key in ("ix", "player", "helper", "rival"):
            np.testing.assert_array_equal(old[key], bank[key])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
            mass = coupling(f, split, bank).sum(2, keepdims=True)
            pred = dict(mix=bank[split + "_full"])
            scores = {}
            for name, design in dict(
                count=x,
                signed=signed,
                signed_recent=np.c_[signed, features["recent"]],
                **{k: np.c_[x, v] for k, v in features.items()},
            ).items():
                scores.update(
                    predict(cv, design, y, delta, target, np.zeros((10, 1)), {name: mass * pred["mix"][:, None]})
                )
                if name in ("count", "recent", "signed"):
                    scores.update(
                        predict(cv, design, y, delta, target, timing, {name + "_mix": mass * pred["mix"][:, None]})
                    )
            loss = {k: ((v - y) ** 2)[:, None] for k, v in scores.items()}
            for scope, (r, reduce) in units.items():
                for name in loss:
                    ref = "signed" if name.startswith("signed") else "count"
                    if ref != name:
                        g.summarize(
                            rows,
                            d.iloc[r].reset_index(drop=True),
                            "brier",
                            split,
                            scope,
                            ref + "_vs_" + name,
                            ["win"],
                            reduce(loss[ref]),
                            reduce(loss[name]),
                        )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitepathprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
