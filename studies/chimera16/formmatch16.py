"""Pair early CT fire with no-shot frames from other rounds. Descriptive only."""

import numpy as np
import pandas as pd
from formcontext16 import contexts
from formfire16 import groups
from formsite16 import features
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    active, axes = contexts(dev, h)
    ix = np.flatnonzero(active & (axes["living_fire_05s"] == "CT"))
    keep = groups(h, ix, axes)["early_no_loss_no_sight"]
    treated = ix[keep]
    assert len(treated) == 251
    raw = h[:n, -1]
    live = raw[:, :, 5] > 0
    count = live.reshape(n, 2, 5).sum(2)
    gear = (live * raw[:, :, 7]).reshape(n, 2, 5).sum(2) / count
    sight = np.load(OUT / "pastview-local.npz")["possible"][:n, -1]
    contact = (sight & (np.arange(10)[:, None] // 5 != np.arange(10) // 5)).any((1, 2))
    silent = ~np.load(OUT / "fireclock-local.npz")["counts"][:n, -1].any(1)
    controls = np.flatnonzero(
        silent & (raw[:, 0, 13] == 0) & (axes["seconds"] == "under40") & (axes["damage_1s"] == "no_loss")
    )
    rd = dev.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    demo = dev.groupby(["series", "demo"]).ngroup().to_numpy()
    half = (dev["round"].to_numpy() - 1) // 12
    sec = dev.seconds.to_numpy()
    z = features(d, h)["site"][:n]
    rows = []
    for level in ("map", "same_half", "site"):
        pairs = []
        for i in treated:
            m = controls[
                (rd[controls] != rd[i])
                & (demo[controls] == demo[i])
                & (contact[controls] == contact[i])
                & (count[controls] == count[i]).all(1)
            ]
            if level != "map":
                m = m[half[m] == half[i]]
            if level == "site":
                m = m[(z[m, 0] > 0) & (z[i, 0] > 0)]
            err = np.c_[(sec[m] - sec[i]) / 5, (gear[m] - gear[i]) / 1000]
            if level == "site":
                err = np.c_[err, (z[m, 1:3] - z[i, 1:3]) / 0.6]
            for k in np.where((abs(err) <= 1).all(1))[0]:
                pairs.append((np.linalg.norm(err[k]), i, m[k]))
        used = set()
        matched = []
        for _, i, j in sorted(pairs):
            if rd[i] in used or rd[j] in used:
                continue
            used.update([rd[i], rd[j]])
            matched.append((i, j))
        a, b = np.array(matched).T
        assert len(used) == 2 * len(a)
        y = dev.win.to_numpy(float)
        for split in ("teams", "maps"):
            p = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"]
            s = dev.series.to_numpy()[a]
            delta = (y[a] - p[a]) - (y[b] - p[b])
            by = pd.DataFrame(dict(s=s, delta=delta)).groupby("s").delta.agg(["size", "sum"]).to_numpy()
            sample = by[np.random.default_rng(16).integers(len(by), size=(10000, len(by)))].sum(1)
            lo, hi = np.quantile(sample[:, 1] / sample[:, 0], [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    level=level,
                    pairs=len(a),
                    series=len(by),
                    clock_gap=np.mean(abs(sec[a] - sec[b])),
                    gear_gap=np.mean(abs(gear[a] - gear[b])),
                    ct_fire_t_win=y[a].mean(),
                    silent_t_win=y[b].mean(),
                    forecast_fire=p[a].mean(),
                    forecast_silent=p[b].mean(),
                    residual_gap=delta.mean(),
                    lower=lo,
                    upper=hi,
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "formmatch.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
