"""Check whether the full prefix adds anything beyond a single early snapshot."""

import numpy as np
import pandas as pd
from balancepath15 import path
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
    usable, now, length, blocks = path(d, h)
    first = np.arange(len(d))
    mean = now - blocks["history"]
    for ix in d.groupby(["series", "demo", "round"]).indices.values():
        seq = ix[np.argsort(d.seconds.to_numpy()[ix])]
        for j, i in enumerate(seq):
            if not usable[i]:
                continue
            prev = seq[j - int(length[i]) : j]
            first[i] = prev[0]
            assert (d.seconds.iloc[i] - d.seconds.iloc[first[i]]) == 5 * len(prev)
            np.testing.assert_allclose(mean[i], now[prev].mean(0), atol=1e-8)
    quiet = gate(h[:n], np.load(DEST / "observed_local.npy", mmap_mode="r")[:n])
    w = weights(dev)
    q = m["candidate"]["win"][:, 1]
    t = d.win.to_numpy()
    rows = []
    state = np.c_[x, now, length, views(np.load(DEST / "dense_local.npy", mmap_mode="r"))["recent"]]
    for split in ("teams", "maps"):
        for side, s in [("t", slice(0, 4)), ("both", slice(None))]:
            current = now[:, s]
            opening = now[first, s]
            history = mean[:, s]
            contrasts = dict(
                first=current - opening,
                history=current - history,
                mean=history,
                early=opening,
                recent=blocks["recent"][:, s],
            )
            shifts = predict(d, state, contrasts, usable, t, n, split)
            shifts["added"] = predict(
                d, np.c_[state, opening, contrasts["recent"]], dict(mid=history), usable, t, n, split
            )["mid"]
            loss = {"base": (q - t[:n]) ** 2}
            for key, delta in shifts.items():
                loss[key] = (update(q, delta, "win") - t[:n]) ** 2
            for ctrl, key in [("base", key) for key in shifts] + [("first", "history"), ("recent", "history")]:
                diff = loss[ctrl] - loss[key]
                by = pd.Series(w * diff).groupby(dev["map"].to_numpy()).sum()
                rows.append(
                    dict(
                        split=split,
                        side=side,
                        ctrl=ctrl,
                        key=key,
                        brier=w @ loss[key],
                        quiet=w @ (quiet * diff),
                        long=w @ ((length[:n] >= 3) * diff),
                        maps=(by > 0).sum(),
                        **interval(dev, w, diff),
                    )
                )
    table = pd.DataFrame(rows)
    print(table.round(7).to_string(index=False))
    table.to_csv(DEST / "balanceaudit.csv", index=False)


if __name__ == "__main__":
    main()
