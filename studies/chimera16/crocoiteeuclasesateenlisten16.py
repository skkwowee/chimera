"""Within-listener comparisons at fixed timestamps, independent of future duel selection."""

import numpy as np
import pandas as pd
from crocoiteeuclasecalicoblend16 import OUT
from crocoiteeuclaseheddlefield16 import axis, project, unit
from crocoiteeuclasesateenstage16 import data, read, store, weave


def summarize(rows, info, r, d, vals):
    if len(r) < 20:
        return
    ids, rev, n = np.unique(r, return_inverse=True, return_counts=True)
    series, g = np.unique(d.series.to_numpy()[ids], return_inverse=True)
    w = np.random.default_rng(914).multinomial(len(series), np.ones(len(series)) / len(series), size=3000)
    for tag, x in vals.items():
        means = np.bincount(rev, x) / n
        boot = w @ np.bincount(g, means) / (w @ np.bincount(g))
        lo, hi = np.quantile(boot, [0.025, 0.975])
        rows.append(
            dict(
                **info,
                endpoint=tag,
                reads=len(r),
                rounds=len(ids),
                series=len(series),
                mean=means.mean(),
                low=lo,
                high=hi,
            )
        )


def main():
    _, d, src, *_ = data()
    a = read("data", weave)
    z = read("field", store)
    i, u, v = a["i"], a["u"], a["v"]
    wall = z["wall"]
    dist = z["dist"]
    x = a["x"][:, 1]
    origin = x[i, u, 2:5].copy()
    origin[:, 2] += 64 - 18 * x[i, u, 7]
    body = x[i, v, 2:5].copy()
    body[:, 2] += 45 - 14 * x[i, v, 7]
    bearing = unit(body - origin)
    angle = project(axis(x)[i, u], bearing)
    bank = np.full((len(x), 10, 10), -1)
    bank[i, u, v] = np.arange(len(i))
    valid = (i < len(src)) & ~wall[:, 0] & ~wall[:, 1] & (dist >= 64) & (a["flash32"][i, u] < 0.1)
    rows = []
    for timing, pulse in [("mid", z["fresh"]), ("end", z["recent"] & ~a["cues"][i, :27, v].any(1))]:
        for kind, label in enumerate(["gun", "step"]):
            ok = valid & pulse[:, kind] & ~z["full"][:, 1 - kind]
            source = np.flatnonzero(ok)
            candidate = bank[i[source, None], u[source, None], 5 * (v[source, None] // 5) + np.arange(5)]
            sep = project(bearing[source, None], bearing[candidate])
            logrange = np.abs(np.log(dist[source, None] / dist[candidate]))
            offset = np.abs(angle[source, None] - angle[candidate])
            keep = (
                (candidate >= 0)
                & valid[candidate]
                & ~z["full"][candidate].any(2)
                & (sep >= 20)
                & (logrange <= np.log(2))
                & (offset <= 45)
            )
            cost = np.where(keep, logrange + offset / 45, np.inf)
            mask = keep.any(1)
            left = source[mask]
            right = candidate[np.arange(len(mask)), cost.argmin(1)][mask]
            assert (u[left] == u[right]).all() and (i[left] == i[right]).all()
            for scope, sel in [
                ("all", left >= 0),
                ("near", dist[left] < 1200),
                ("far", dist[left] >= 1200),
                ("blocked", ~wall[left].any(1) & ~wall[right].any(1)),
            ]:
                l = left[sel]
                r = right[sel]
                post = z["post"][l] - z["post"][r]
                pre = z["pre"][l] - z["pre"][r]
                vals = dict(
                    post=post,
                    pre=pre,
                    change=post - pre,
                    big=(z["post"][l] > 5).astype(float) - (z["post"][r] > 5),
                    rangegap=dist[l] - dist[r],
                    anglegap=angle[l] - angle[r],
                )
                summarize(rows, dict(timing=timing, cue=label, scope=scope), a["r"][i[l]], d, vals)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasesateenlisten.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
