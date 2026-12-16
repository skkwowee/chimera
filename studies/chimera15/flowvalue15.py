"""Test observed opponent movement and whether the team retained the earlier location."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from densemarks15 import views
from markshift15 import update
from openingref15 import predict
from quietgate15 import gate
from stackmark15 import inputs
from swing15 import DEST, weights


def features(p):
    start, end = p[:, 0], p[:, 1]
    dist = np.linalg.norm(start[:, :, None] - start[:, None], axis=-1)
    later = np.linalg.norm(start[:, :, None] - end[:, None], axis=-1)
    side = np.arange(10) // 5
    same = side[:, None] == side[None, :]
    inside = (~same & (dist - later >= 400) & (later <= 750)).any(-1)
    outside = (~same & (later - dist >= 400) & (dist <= 750)).any(-1)
    stay = np.diagonal(later, axis1=1, axis2=2) <= 400
    mate = (same & ~np.eye(10, dtype=bool) & (later <= 400)).any(-1)

    def pool(*v):
        return np.stack(v, -1).reshape(len(p), 2, 5, -1).sum(2).reshape(len(p), -1)

    def jointly(a, b):
        return pool(a & stay, a & ~stay & mate, b & stay, b & ~stay & mate)

    return pool(inside, outside, stay, ~stay & mate), dict(
        linked=jointly(inside, outside),
        peer=jointly(*[np.roll(v.reshape(len(p), 2, 5), 1, 2).reshape(v.shape) for v in (inside, outside)]),
        incoming=jointly(inside, outside).reshape(len(p), 2, 4)[:, :, :2].reshape(len(p), 4),
        outgoing=jointly(inside, outside).reshape(len(p), 2, 4)[:, :, 2:].reshape(len(p), 4),
    )


def main():
    d, h, y, dev, m, x = inputs()
    n = len(dev)
    usable = (h[:, -1, :, 5] > 0).all(1)
    p = h[:, [6, 16], :, :3]
    counts, blocks = features(p)
    order = [3, 0, 2, 4, 1, 6, 9, 7, 5, 8]
    check, alt = features(p[:, :, order])
    np.testing.assert_array_equal(counts, check)
    np.testing.assert_array_equal(blocks["linked"], alt["linked"])
    quiet = gate(h[:n], np.load(DEST / "observed_local.npy", mmap_mode="r")[:n])
    w = weights(dev)
    q = m["candidate"]["win"][:, 1]
    t = d.win.to_numpy()
    rows = []
    state = np.c_[x, counts, views(np.load(DEST / "dense_local.npy", mmap_mode="r"))["recent"]]
    for split in ("teams", "maps"):
        shifts = predict(d, state, blocks, usable, t, n, split)
        loss = {"base": (q - t[:n]) ** 2}
        for key, delta in shifts.items():
            loss[key] = (update(q, delta, "win") - t[:n]) ** 2
        for ctrl, key in [("base", key) for key in shifts] + [("peer", "linked")]:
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
    table.to_csv(DEST / "flowvalue.csv", index=False)


if __name__ == "__main__":
    main()
