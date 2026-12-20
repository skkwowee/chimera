"""Frozen half-difference transfer audit, development only, with and without inactive windows."""

import numpy as np
import pandas as pd
from formrange16 import features
from history16 import OUT, development, load_forecasts
from order16 import interval, score, weights


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    y = dev.win.to_numpy()
    z = np.load(OUT / "focuswall-local.npz")
    r, j = z["r"], z["j"]
    m = features(h, r, j)
    grid = np.zeros((len(d), 2, 5))
    grid[r, j // 5, j % 5] = 1
    count = grid[:n].sum(2)
    grid[r, j // 5, j % 5] = m["ray2000"]
    avg = grid[:n].sum(2) / count.clip(min=1)
    pre = h[:n, -1, 0, 13] == 0
    active = (count.sum(1) > 0) & pre
    assert active.sum() == 1888
    rows = []
    groups = []
    for split in ("teams", "maps"):
        v = np.load(OUT / f"formwin-{split}-local.npz")
        frozen = np.load(OUT / f"territorymix-{split}-local.npz")
        delta = np.where(pre, v["ray2000"] - v["state"], 0)
        for side in range(2):
            only = active & (count[:, side] > 0) & (count[:, 1 - side] == 0)
            for name, keep in dict(
                low=avg[:, side] < 0.5, middle=(avg[:, side] >= 0.5) & (avg[:, side] < 0.9), high=avg[:, side] >= 0.9
            ).items():
                ix = np.flatnonzero(only & keep)
                wt = w[ix] / w[ix].sum()
                sign = 1 - 2 * side
                groups.append(
                    dict(
                        split=split,
                        side=side,
                        band=name,
                        n=len(ix),
                        mean=wt @ avg[ix, side],
                        adjustment=sign * wt @ delta[ix],
                        residual=sign * wt @ (y - frozen["incumbent"])[ix],
                    )
                )
        for ref in ("incumbent", "pressure", "pressure_mean"):
            p = frozen[ref]
            for model, ctrl in [
                ("ray2000", "state"),
                ("isotropic", "state"),
                ("ray2000", "isotropic"),
                ("controlled", "space"),
            ]:
                for scope, mask in dict(all=pre, active=active).items():
                    q = np.clip(p + np.where(mask, 0.5 * (v[model] - v[ctrl]), 0), 0, 1)
                    gain = (y - p) ** 2 - (y - q) ** 2
                    allseries = dev.series.unique()
                    loo = [np.average(gain[dev.series != s], weights=w[dev.series != s]) for s in allseries]
                    rows.append(
                        dict(
                            split=split,
                            reference=ref,
                            model=model,
                            control=ctrl,
                            scope=scope,
                            base=w @ (y - p) ** 2,
                            brier=w @ (y - q) ** 2,
                            ece=score(q, y, w)["ece"],
                            logloss=-w @ np.log(np.where(y, q, 1 - q).clip(1e-7)),
                            min_without_series=min(loo),
                            **interval(dev, w, gain),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "formtransfer.csv", index=False)
    table = pd.DataFrame(groups)
    table.to_csv(OUT / "formbands.csv", index=False)
    print(table.round(5).to_string(index=False))
    print(out.query("model=='ray2000' and control=='state'").round(7).to_string(index=False))


if __name__ == "__main__":
    main()
