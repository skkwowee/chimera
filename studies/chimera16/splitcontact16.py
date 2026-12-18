"""Did other defenders rotate away after damage by or to a noncarrier?

Drop all windows with more than one T involved in the contact interval.
Define both destinations at t=-2s and hold them fixed throughout. No
round outcomes or observations beyond the forecast cutoff are used.
"""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts


def sample(h, n):
    paths = np.load(OUT / "forkpath-local.npz")
    ix = np.flatnonzero(paths["source"][:n] > 0)
    dist = paths["dist"][ix, ..., 0]
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -5:, :5, 0]
    c = inv[:, -1].argmax(1)
    row = np.arange(len(ix))
    stable = (inv[row, :, c] > 0).all(1)
    state = h[ix, -5:]
    hit = np.load(DEST / "contact_local.npy", mmap_mode="r")[ix, -8:]
    links = (hit[:, :, :5, 5:] | hit[:, :, 5:, :5].transpose(0, 1, 3, 2)).astype(bool)
    # Damage ticks in (-2,-1] followed by a full observation second.
    event = links[:, 4:6].any(1)
    who = event.any(2)
    t = who.argmax(1)
    dest = dist[row, :, 0, c].argmin(1)
    site = dist[row, :, 0, t].argmin(1)
    valid = stable & (who.sum(1) == 1) & (t != c) & (state[row, 0, t, 5] > 0)
    rival = site != dest
    nearby = dist[row, site, 0, t]
    carrier = dist[row, dest, 0, c]
    clear = (np.abs(np.diff(dist[row, :, 0, c], axis=1)[:, 0]) > 300) & (
        np.abs(np.diff(dist[row, :, 0, t], axis=1)[:, 0]) > 300
    )
    clean = ~links[:, :4].any((1, 2, 3))
    latest = links[:, 5].any((1, 2)) & ~links[:, 4].any((1, 2))
    live = state[:, -1, 5:, 5] > 0
    involved = event.any(1)
    out = []
    for role, choose in dict(other=live & ~involved, direct=live & involved).items():
        # One observation per window, average across eligible defenders.
        i, j = np.where(choose & valid[:, None])
        a = dist[i, dest[i], :, 5 + j]
        b = dist[i, 1 - dest[i], :, 5 + j]
        xyz = h[ix[i], -9::2, 5 + j, :3]
        fixed = state[i, 0, c[i], :3]
        line = np.linalg.norm(xyz - fixed[:, None], axis=2)
        active = np.linalg.norm(xyz[:, -1] - xyz[:, -2], axis=1)
        part = pd.DataFrame(
            dict(
                ix=ix[i],
                role=role,
                opposite=rival[i],
                near=nearby[i],
                carrier=carrier[i],
                clear=clear[i],
                clean=clean[i],
                latest=latest[i],
                defended=a[:, 0] < b[:, 0],
                origin=a[:, 0],
                other=b[:, 0],
                speed=active,
                away=(a[:, 2] - a[:, 1]).clip(-300, 300),
                toward=(b[:, 1] - b[:, 2]).clip(-300, 300),
                shift=(a[:, 2] - a[:, 1] > 50) & (b[:, 1] - b[:, 2] > 50),
                away_line=line[:, -1] - line[:, -2],
                pre_line=line[:, 2] - line[:, 1],
            )
        )
        out.append(part)
    return pd.concat(out, ignore_index=True)


def main():
    dev = load_forecasts()[0]
    _, h, _, _ = development()
    f = sample(h, len(dev))
    rows = []
    for scope, mask in dict(
        broad=f.near <= 1500,
        matched=f.near <= 1000,
        near=f.near <= 1000,
        both=(f.near <= 1000) & (f.carrier <= 1400),
        distinct=(f.near <= 1000) & f.clear,
        quiet=(f.near <= 1000) & f.clean,
        guard=(f.near <= 1000) & f.defended,
        late=(f.near <= 1000) & f.latest,
    ).items():
        for role, sub in f[mask].groupby("role"):
            g = sub.groupby("ix").mean(numeric_only=True)
            if scope == "matched":
                from scipy.optimize import linear_sum_assignment

                z = g[["origin", "other", "carrier", "near", "pre_line"]].to_numpy() / np.array(
                    [750, 750, 1250, 700, 100]
                )
                a = np.flatnonzero(g.opposite > 0)
                b = np.flatnonzero(g.opposite == 0)
                if not len(a) * len(b):
                    continue
                gap = abs(z[a, None] - z[b])
                ok = (gap <= 1).all(2)
                i, j = linear_sum_assignment(np.where(ok, (gap**2).sum(2), 1e6))
                use = ok[i, j]
                if not use.any():
                    continue
                g = g.iloc[np.r_[a[i[use]], b[j[use]]]]
            series = dev.series.to_numpy()[g.index]
            opposite = g.opposite.to_numpy() > 0
            vals = dict(
                nav=g.away,
                alternate=g.toward,
                rotation=g["shift"],
                speed=g.speed,
                line=g.away_line,
                prior=g.pre_line,
                change=g.away_line - g.pre_line,
                origin=g.origin,
            )
            for name, values in vals.items():
                x = values.to_numpy()
                by = pd.DataFrame(dict(x=x, series=series, opp=opposite)).groupby(["series", "opp"]).x.mean().unstack()
                if len(by.columns) < 2:
                    continue
                paired = by.dropna()
                contrasts = paired[True] - paired[False]
                rows.append(
                    dict(
                        scope=scope,
                        role=role,
                        metric=name,
                        opposite_n=opposite.sum(),
                        same_n=(~opposite).sum(),
                        opposite=x[opposite].mean(),
                        same=x[~opposite].mean(),
                        gap=x[opposite].mean() - x[~opposite].mean(),
                        paired_series=len(paired),
                        higher=(contrasts > 0).sum(),
                        paired_gap=contrasts.mean(),
                    )
                )
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "splitcontact.csv", index=False)
    print(
        tab[(tab.scope == "near") | ((tab.role == "other") & tab.metric.isin(["nav", "rotation", "change"]))]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
