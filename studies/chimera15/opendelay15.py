"""Predict the first observed advantage change or round resolution over longer horizons."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from densemarks15 import views
from openingaudit15 import variants
from quietgate15 import gate
from sklearn.linear_model import LogisticRegression
from stackmark15 import inputs
from swing15 import DEST, partition, round_weights, weights


def outcomes(d, y):
    keys = ["series", "demo", "round", "seconds"]
    nxt = d.set_index(keys).index.get_indexer(d.assign(seconds=d.seconds + 5).set_index(keys).index)
    linked = nxt >= 0
    np.testing.assert_array_equal(d.fold.to_numpy()[linked], d.fold.to_numpy()[nxt[linked]])
    assert (y[linked] < 3).all()
    result = np.select([y == 3, y == 4], [0, 2], default=y)
    current = np.arange(len(d))
    for step in range(1, 7):
        if step in (1, 2, 4, 6):
            yield 5 * step, result.copy()
        pending = np.flatnonzero(result == 1)
        current[pending] = nxt[current[pending]]
        rows = current[pending]
        result[pending] = np.select([rows < 0, y[rows] == 3, y[rows] == 4], [-1, 0, 2], default=y[rows])


def main():
    d, h, y, dev, _, x = inputs()
    n = len(dev)
    count, z = variants(d, h)
    usable = count > 0
    state = np.c_[x, count, views(np.load(DEST / "dense_local.npy", mmap_mode="r"))["recent"]]
    quiet = gate(h[:n], np.load(DEST / "observed_local.npy", mmap_mode="r")[:n])
    features = z["mean"][:, :4]
    rows = []
    for seconds, out in outcomes(d, y):
        for split in ("teams", "maps"):
            forecasts = np.full((n, 3, 3), np.nan)
            for f in range(8):
                tr, te = partition(d, f)
                for name in [None] if split == "teams" else sorted(d.iloc[te]["map"].unique()):
                    same = d["map"].eq(name).to_numpy()
                    train = tr[usable[tr] & (out[tr] >= 0) & ~same[tr]]
                    test = te[usable[te] & (same[te] if name is not None else True)]
                    if not len(test):
                        continue

                    def scale(v, train=train, test=test):
                        return ((v[np.r_[train, test]] - v[train].mean(0)) / v[train].std(0).clip(min=1e-4)).clip(-6, 6)

                    c = scale(state)
                    wt = round_weights(d.iloc[train])
                    for k, a in enumerate(
                        (c, np.c_[c, 0.8660254 * scale(features)], np.c_[c, 0.8660254 * scale(z["opposite"][:, 4:8])])
                    ):
                        model = LogisticRegression(C=0.005, max_iter=400).fit(
                            a[: len(train)], out[train], sample_weight=wt / wt.mean()
                        )
                        forecasts[test, k] = model.predict_proba(a[len(train) :])
            np.testing.assert_allclose(forecasts[usable[:n]].sum(2), 1)
            for group, mask in (("ten", usable[:n]), ("quiet", usable[:n] & quiet)):
                resolved = mask & (out[:n] >= 0)
                for task in ("change", "direction", "joint"):
                    idx = np.flatnonzero(resolved & (out[:n] != 1)) if task == "direction" else np.flatnonzero(resolved)
                    frame = dev.iloc[idx]
                    w = weights(frame)
                    a = forecasts[idx]
                    if task == "change":
                        losses = (a[:, :, 1] - (out[idx, None] == 1)) ** 2
                    elif task == "direction":
                        losses = (a[:, :, 2] / (a[:, :, 0] + a[:, :, 2]) - (out[idx, None] == 2)) ** 2
                    else:
                        losses = ((a - np.eye(3)[out[idx], None]) ** 2).sum(2)
                    for key, k in (("state", 0), ("opposite", 2)):
                        ref, new = losses[:, k], losses[:, 1]
                        diff = ref - new
                        by = pd.Series(w * diff).groupby(frame["map"].to_numpy()).sum()
                        rows.append(
                            dict(
                                seconds=seconds,
                                split=split,
                                group=group,
                                task=task,
                                control=key,
                                windows=len(idx),
                                missing=(mask & ~resolved).sum(),
                                reference=w @ ref,
                                brier=w @ new,
                                maps=(by > 0).sum(),
                                **interval(frame, w, diff),
                            )
                        )
            print(seconds, split, flush=True)
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(DEST / "opendelay.csv", index=False)


if __name__ == "__main__":
    main()
