"""Compare turns to the first newly visible opponent and a still-hidden one.

Same observer, same time. Freeze both bearings at onset for pretrend
and response. Observer must survive the next half-second. No opponent
survival or later visibility is required.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def opportunities():
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    n = len(dev)
    np.testing.assert_array_equal(dev.win, d.win[:n])
    x = h[:n, -9:]
    side = np.arange(10) // 5
    seen = np.load(OUT / "pastview-local.npz")["possible"][:n] & (side[:, None] != side)
    chunks = []
    for k in range(1, 8):
        first = ~seen[:, :k].any((1, 3)) & (seen[:, k].sum(2) == 1)
        r, a = np.where(first & (x[:, k + 1, :, 5] > 0))
        b = seen[r, k, a].argmax(1)
        valid = (side != side[a, None]) & (x[r, k, :, 5] > 0)
        candidates = valid & ~seen[r, k, a]
        eye = x[r, k, a, :3].copy()
        eye[:, 2] += 64 - 18 * x[r, k, a, 11]
        body = x[r, k, :, :3].copy()
        body[:, :, 2] += 45 - 14 * x[r, k, :, 11]
        delta = body - eye[:, None]
        dist = np.linalg.norm(delta, axis=2).clip(min=1)
        bearing = delta / dist[:, :, None]
        yaw, pitch = np.deg2rad(x[r, k - 1 : k + 2, a, 3:5]).transpose(2, 0, 1)
        view = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)
        error = np.rad2deg(np.arccos((view[:, :, None] * bearing[:, None]).sum(-1).clip(-1, 1)))
        start = error[:, 1]
        pre = error[:, 0] - start
        turn = start - error[:, 2]
        idx = np.arange(len(r))

        def gap(z, idx=idx, b=b):
            return abs(z - z[idx, b, None])

        angle = gap(start)
        trend = gap(pre)
        spacing = gap(np.log(dist))
        for mode, lim, ratio in (
            ("standard", 10, None),
            ("tight", 5, None),
            ("range", 10, 1.5),
            ("tight_range", 5, 1.5),
        ):
            ok = candidates & (angle <= lim) & (trend <= lim)
            if ratio is not None:
                ok &= spacing <= np.log(ratio)
            g = np.flatnonzero(ok.any(1))
            cost = angle + trend + spacing * lim
            other = np.where(ok, cost, np.inf).argmin(1)[g]
            assert (b[g] != other).all() and ok[g, other].all()
            data = {}
            for key, opponent in (("new", b[g]), ("hidden", other)):
                for label, values in (("angle", start), ("pre", pre), ("turn", turn), ("distance", dist)):
                    data[f"{key}_{label}"] = values[g, opponent]
            chunks.append(
                pd.DataFrame(dict(mode=mode, row=r[g], actor=a[g], series=dev.series.to_numpy()[r[g]], **data))
            )
    t = pd.concat(chunks, ignore_index=True)
    assert not t.duplicated(["mode", "row", "actor"]).any()
    return t


def main():
    t = opportunities()
    rows = []
    for mode, group in t.groupby("mode"):
        for sample, g in (("all", group), ("off_axis", group[(group.new_angle >= 10) & (group.hidden_angle >= 10)])):
            if g.empty:
                continue
            delta = g.new_turn - g.hidden_turn
            by = delta.groupby(g.series).mean()
            rows.append(
                dict(
                    mode=mode,
                    sample=sample,
                    pairs=len(g),
                    windows=g.row.nunique(),
                    series=len(by),
                    positive_series=(by > 0).sum(),
                    new_closer=(delta > 0.05).sum(),
                    hidden_closer=(delta < -0.05).sum(),
                    ties=(delta.abs() <= 0.05).sum(),
                    new_10=(g.new_turn >= 10).sum(),
                    hidden_10=(g.hidden_turn >= 10).sum(),
                    mean_delta=delta.mean(),
                    median_delta=delta.median(),
                    **{k: g[k].mean() for k in g if k.startswith(("new_", "hidden_"))},
                )
            )
    out = pd.DataFrame(rows)
    assert (out.pairs == out.new_closer + out.hidden_closer + out.ties).all()
    print(out.round(3).to_string(index=False))
    out.to_csv(OUT / "turnonset.csv", index=False)


if __name__ == "__main__":
    main()
