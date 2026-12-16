"""Compare opening proximity with frozen teams and the previous regulation round."""

import numpy as np
import pandas as pd
from balancepath15 import balance, path
from checksubstitute15 import interval
from densemarks15 import views
from markshift15 import update
from openingref15 import predict
from quietgate15 import gate
from stackmark15 import inputs
from swing15 import DEST, weights


def main():
    d, h, y, dev, m, x = inputs()
    n = len(dev)
    usable, now, length, _ = path(d, h)
    keys = ["series", "demo", "round", "seconds"]
    index = d.set_index(keys).index
    first = index.get_indexer(d.assign(seconds=d.seconds - 5 * length).set_index(keys).index)
    assert (first >= 0).all()
    prior = index.get_indexer(d.assign(round=d["round"] - 1, seconds=d.seconds - 5 * length).set_index(keys).index)
    usable &= (
        (prior >= 0)
        & (d["round"].to_numpy() <= 24)
        & (~d["round"].isin([1, 13]).to_numpy())
        & (h[prior, -1, :, 5] > 0).all(1)
    )
    print(usable[:n].sum())
    p = h[first, -1, :, :3].astype(float) / 1000
    old = h[first, 0, :, :3].astype(float) / 1000

    def score(a, b):
        return balance(np.concatenate([a[:, :5], b[:, 5:]], 1)[:, None])[:, 0, :4]

    early = score(p, p)
    np.testing.assert_allclose(early, now[first, :4])
    blocks = dict(early=early, old=score(old, old), t_moves=score(p, old), ct_moves=score(old, p), prior=now[prior, :4])
    quiet = gate(h[:n], np.load(DEST / "observed_local.npy", mmap_mode="r")[:n])
    w = weights(dev)
    q = m["candidate"]["win"][:, 1]
    t = d.win.to_numpy()
    rows = []
    state = np.c_[x, now, length, views(np.load(DEST / "dense_local.npy", mmap_mode="r"))["recent"]]
    for split in ("teams", "maps"):
        shifts = predict(d, state, blocks, usable, t, n, split)
        shifts["joint"] = predict(
            d,
            np.c_[state, blocks["old"], blocks["t_moves"], blocks["ct_moves"]],
            dict(joint=early),
            usable,
            t,
            n,
            split,
        )["joint"]
        loss = {"base": (q - t[:n]) ** 2}
        for key, delta in shifts.items():
            loss[key] = (update(q, delta, "win") - t[:n]) ** 2
        for ctrl, key in [("base", key) for key in shifts] + [(key, "early") for key in blocks if key != "early"]:
            diff = loss[ctrl] - loss[key]
            by = pd.Series(w * diff).groupby(dev["map"].to_numpy()).sum()
            rows.append(
                dict(
                    split=split,
                    ctrl=ctrl,
                    key=key,
                    brier=w @ loss[key],
                    quiet=w @ (quiet * diff),
                    maps=(by > 0).sum(),
                    **interval(dev, w, diff),
                )
            )
    table = pd.DataFrame(rows)
    print(table.round(7).to_string(index=False))
    table.to_csv(DEST / "balancefreeze.csv", index=False)


if __name__ == "__main__":
    main()
