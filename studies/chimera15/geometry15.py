"""Partition endpoint changes by observable map context using original weights."""

import numpy as np
import pandas as pd
from candidate15 import construct
from compare15 import data, evaluate
from context15 import compare
from history15 import blend
from robust15 import outcomes
from swing15 import DEST, load_forecasts, weights


def paired(prefix, control, n, suffix="paired"):
    compare(prefix, n)
    frame, y, base, valid = data()
    models = {
        path.stem.split("-")[-1]: blend(path.stem, valid, base) for path in sorted(DEST.glob(f"{prefix}-17-1-1-*.npy"))
    }
    ref = models.pop(control)
    result = evaluate(frame, y, ref, models)
    result.to_csv(DEST / f"{prefix}_{suffix}.csv", index=False)
    print(result[["recipe", "gain", "lower", "upper", "improved"]].round(6).to_string(index=False))


def main():
    from features14 import ROOT

    paired("aug", "identity", 6)
    d, y, m = load_forecasts()
    p = construct(m["candidate"])
    losses = {k: outcomes(v, y)["endpoint"] for k, v in p.items()}
    gain = losses["offsets"] - losses["both"]
    w = weights(d)
    h = np.load(ROOT / "history.npy", mmap_mode="r")[:, -1]
    live = h[:, :, 5] > 0
    delta = h[:, :5, None, :3] - h[:, None, 5:, :3]
    mask = live[:, :5, None] & live[:, None, 5:]
    dist = np.where(mask, np.linalg.norm(delta, axis=-1), np.inf)
    direct = dist.min((1, 2))
    closest = dist.reshape(len(d), 25).argmin(1)
    height = np.abs(delta[..., 2]).reshape(len(d), 25)[np.arange(len(d)), closest]
    route = np.load("outputs/chimera13/routes.npy", mmap_mode="r")[: len(d), -1, :, 2] * 1500
    gap = np.where(live, route, np.inf).min(1) - direct
    assert np.isfinite(gap).all()
    axes = {
        "clock": np.digitize(d.seconds, [30, 60, 90]),
        "height": height >= 100,
        "detour": gap >= 500,
        "ten": live.all(1),
        "objective": h[:, 0, 13] > 0,
    }
    rows = []
    for axis, values in axes.items():
        for name, group in [("nuke", d["map"].eq("nuke").to_numpy()), ("other", d["map"].ne("nuke").to_numpy())]:
            for value in np.unique(values):
                take = group & (values == value)
                if not take.any():
                    continue
                mass = w[take].sum()
                contribution = w[take] @ gain[take]
                rows.append(
                    dict(
                        axis=axis,
                        map=name,
                        group=int(value),
                        windows=int(take.sum()),
                        series=d[take].series.nunique(),
                        mass=mass,
                        contribution=contribution,
                        gain=contribution / mass,
                    )
                )
    tab = pd.DataFrame(rows)
    np.testing.assert_allclose(tab.groupby("axis").contribution.sum(), w @ gain)
    np.testing.assert_allclose(tab.groupby("axis").mass.sum(), 1)
    print(tab[tab["map"] == "nuke"].round(6).to_string(index=False))
    tab.to_csv(DEST / "geometry.csv", index=False)


if __name__ == "__main__":
    main()
