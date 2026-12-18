"""Victim-facing separation between two threats at cutoff. Development only.
Sight is a replay approximation. Pair matching excludes reused rounds.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import OUT, development, load_forecasts


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    d, h, _, _ = development()
    np.testing.assert_array_equal(d.win[:n], dev.win)
    x = h[:n, -1]
    live = x[:, :, 5] > 0
    s = np.arange(10) // 5
    valid = live[:, :, None] & live[:, None, :] & (s[:, None] != s)
    aim = degrees(x).transpose(0, 2, 1)
    past = np.load(OUT / "pastview-local.npz")["possible"][:n, -3:].transpose(0, 1, 3, 2)
    sight = past[:, -1]
    vec = x[:, None, :, :3] - x[:, :, None, :3]
    dist = np.linalg.norm(vec, axis=3)
    tick = np.load(OUT / "outcomes-local.npz")["when"][:n]
    forecast = {k: np.load(OUT / f"conversion-{k}-local.npz")["current_awp"] for k in ("teams", "maps")}
    rid = dev.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    rows = []
    for group, mask in dict(
        sight=valid & sight,
        recent=valid & past.any(1),
        aim=valid & (aim <= 20) & (dist <= 1800),
        close=valid & (dist <= 1000),
    ).items():
        r, v = np.where(mask.sum(2) >= 2)
        # Best two by aim then a soft range penalty, without using separation.
        j = np.argsort(np.where(mask, aim + dist / 100, np.inf), axis=2)[r, v, :2]
        ij = (r[:, None], v[:, None], j)
        unit = vec[ij] / dist[ij][..., None].clip(min=1)
        sep = np.rad2deg(np.arccos((unit[:, 0] * unit[:, 1]).sum(1).clip(-1, 1)))
        lost = np.where(v < 5, 1 - dev.win.to_numpy()[r], dev.win.to_numpy()[r])
        death = (tick[r, v] > 0) & (tick[r, v] <= 128)
        forecasts = {k: np.where(v < 5, 1 - p[r], p[r]) for k, p in forecast.items()}
        gap = live[r, :5].sum(1) - live[r, 5:].sum(1)

        def report(label, ix, group=group, r=r, sep=sep, ij=ij, death=death, lost=lost, forecasts=forecasts):
            if not len(ix):
                return
            row = dict(
                group=group,
                subset=label,
                observations=len(ix),
                rounds=np.unique(rid[r[ix]]).size,
                series=dev.iloc[r[ix]].series.nunique(),
                separation=sep[ix].mean(),
                range_mean=dist[ij][ix].mean(),
                aim_mean=aim[ij][ix].mean(),
                sighted=sight[ij][ix].sum(1).mean(),
                death=death[ix].mean(),
                loss=lost[ix].mean(),
            )
            for k, p in forecasts.items():
                row[k + "_forecast"] = p[ix].mean()
                row[k + "_excess"] = row["loss"] - row[k + "_forecast"]
            rows.append(row)

        wide = np.flatnonzero(sep >= 60)
        narrow = np.flatnonzero(sep <= 30)
        report("wide", wide)
        report("narrow", narrow)
        # Match on both ranges and aim errors, number in possible view, live count gap,
        # HP, plant and side. Multiple victims from the same round cannot enter twice.
        f = np.c_[np.sort(dist[ij], 1) / 300, np.sort(aim[ij], 1) / 15, x[r, v, 5] / 40, gap, live[r].sum(1) / 2]
        pairs = []
        count = sight[ij].sum(1)
        for i in wide:
            u = narrow[
                (s[v[narrow]] == s[v[i]])
                & (rid[r[narrow]] != rid[r[i]])
                & (x[r[narrow], 0, 13] == x[r[i], 0, 13])
                & (count[narrow] == count[i])
            ]
            delta = abs(f[u] - f[i])
            ok = np.flatnonzero(delta.max(1) <= 1)
            pairs.extend((cost, i, k) for cost, k in zip(delta[ok].sum(1), u[ok], strict=True))
        used = set()
        keep = []
        for _, i, k in sorted(pairs):
            ids = {rid[r[i]], rid[r[k]]}
            if ids & used:
                continue
            used.update(ids)
            keep.append((i, k))
        if keep:
            report("matched_wide", np.array(keep)[:, 0])
            report("matched_narrow", np.array(keep)[:, 1])
    pd.DataFrame(rows).to_csv(OUT / "angleaudit.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
