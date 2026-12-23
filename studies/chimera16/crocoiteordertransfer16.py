"""Transfer post-kill injury summaries to preplant miss trios.
Sum injury recency among living players at the observed tick.
All relative signs use the focal player's side. Also integrate the
order ensemble independently of the predicted casualty margin.
"""

import numpy as np
import pandas as pd
from crocoitefirenet16 import k as events
from crocoiteorderalert16 import FILE, OLD, development, endpoints, g, labels, local, m, mixes, order, plans, read
from crocoiteorderprice16 import LAW, coupling, ingredients, orient, predict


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

    def pulse(lag):
        pos = np.searchsorted(log, now - lag, "right") - 1
        dt = np.where(pos >= 0, now - lag - log[pos.clip(0)], 999).clip(0, 999)
        return mask * np.exp(-dt / 12) * (2 * side - 1)

    v = pulse(1)
    roles = np.stack([actor, helper, rival, side & ~actor & ~helper, ~side & ~rival], 2)
    assert np.all(roles.sum(2) == 1)
    return dict(
        recent=v.sum(1)[:, None],
        stale=pulse(32).sum(1)[:, None],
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
            pred = mixes(cv, bank, old, split, bins, np.eye(10)[target])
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
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteordertransfer.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
