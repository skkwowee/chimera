"""Recover step emitters given the count among living teammates.

Equal weight per informative team/window for exact set recovery. Recall pools
positive players. Ties use exact expectations under uniform tie breaking.
Only movement scores use horizontal positions. Coverage is a separate control.
"""

from math import comb

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    sound = np.load(OUT / "demosound-local.npz")
    available = sound["available"]
    labels = sound["events"][:, -4:, :, 1, 0].any(1)
    live = h[:, -1, :, 5] > 0
    assert (h[:, -5:, :, 5] > 0).all(1)[live].all()
    move = np.linalg.norm(np.diff(h[:, -5:, :, :2], axis=1), axis=3)
    case = np.arange(len(d)).repeat(2)
    alive = live.reshape(-1, 5)
    y = labels.reshape(-1, 5) & alive
    k = y.sum(1)
    m = alive.sum(1)
    valid = (m > 0) & available[case]
    mixed = valid & (k > 0) & (k < m)
    r = case[mixed]
    tab = np.array([[comb(i, j) for j in range(6)] for i in range(6)])
    active = alive[mixed]
    truth = y[mixed]
    count = k[mixed]
    size = m[mixed]
    null = 1 / tab[size, count]
    scores = dict(
        path=move.sum(1),
        peak=move.max(1),
        net=np.linalg.norm(h[:, -1, :, :2] - h[:, -5, :, :2], axis=2),
        coverage=np.load(OUT / "territorycheck-local.npz")["marginal"],
    )
    rows = []
    for name, a in scores.items():
        v = np.where(active, a.reshape(-1, 5)[mixed], -np.inf)
        assert np.isfinite(v[active]).all()
        cutoff = np.sort(v, axis=1)[np.arange(len(r)), -count]
        tied = v == cutoff[:, None]
        t = tied.sum(1)
        higher = v > cutoff[:, None]
        take = count - higher.sum(1)
        p = higher + tied * (take / t)[:, None]
        np.testing.assert_allclose(p.sum(1), count)
        recovered = (p * truth).sum(1)
        possible = ~((higher & ~truth) | ((v < cutoff[:, None]) & truth)).any(1)
        exact = possible / tab[t, take]
        for group, g in [("scored", np.arange(len(d)) < n), ("extra", np.arange(len(d)) >= n)]:
            scopes = dict(
                all=g,
                pre=g & (h[:, -1, 0, 13] == 0),
                early=g & (d.seconds.to_numpy() < 40),
                mid=g & d.seconds.between(40, 79).to_numpy(),
                late=g & (d.seconds.to_numpy() >= 80),
            )
            for key in sorted(d["map"].unique()):
                scopes[key] = g & (d["map"].to_numpy() == key)
            for scope, mask in scopes.items():
                q = mask[r]
                if not q.any():
                    continue
                base = mask[case] & valid
                assert base.sum() == (base & (k == 0)).sum() + (base & (k == m)).sum() + q.sum()
                rows.append(
                    dict(
                        group=group,
                        scope=scope,
                        model=name,
                        team_windows=base.sum(),
                        unavailable=(mask[case] & ~available[case]).sum(),
                        none=(base & (k == 0)).sum(),
                        all_step=(base & (k == m)).sum(),
                        mixed=q.sum(),
                        series=d.iloc[r[q]].series.nunique(),
                        ties=(t[q] > take[q]).sum(),
                        emitters=count[q].sum(),
                        exact=exact[q].mean(),
                        random_exact=null[q].mean(),
                        recall=recovered[q].sum() / count[q].sum(),
                        random_recall=(count[q] ** 2 / size[q]).sum() / count[q].sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "stepranking.csv", index=False)


if __name__ == "__main__":
    main()
