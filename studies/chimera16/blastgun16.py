"""Does a recent blast predict directed firearm damage beyond ongoing activity?"""

import numpy as np
import pandas as pd
from firstrike16 import angles
from history16 import DEST, OUT, development, folds, load_forecasts
from perception16 import channels
from sklearn.linear_model import LogisticRegression


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    info = channels(h, True)
    g = np.load(OUT / "blastgeom-local.npz")
    side = np.arange(10) // 5
    r, a, b = np.where(
        (g["count"] == 1) & info["available"][:, -1] & (info["flash"][:, -1, :, None] <= 0) & (side[:, None] != side)
    )
    age = g["age"][r, a, b] / 64
    gap = g["recent_gap"][r, a, b]
    blast = np.isfinite(gap)
    near = gap <= 100
    ticks = np.load(OUT / "gunlabels-local.npy")[r, a, b]
    y, other = ((ticks > 0) & (ticks <= 64)).T
    pooled = np.load(OUT / "outcomes-local.npz")["damage"][r, a, b]
    np.testing.assert_array_equal(y | other, (pooled > 0) & (pooled <= 64))
    prior = np.load(DEST / "contact_local.npy", mmap_mode="r")[:, -4:]
    fire = np.load(OUT / "fireclock-local.npz")["counts"]
    exchange = prior[r, :, a, b].any(1) | prior[r, :, b, a].any(1)
    actor = fire[r, :, a].any(1)
    target = fire[r, :, b].any(1)
    quiet = ~(actor | target | exchange)
    spot = np.load(OUT / "spots-local.npy", mmap_mode="r")
    dist, aim = angles(h[:, -1])
    base = np.column_stack(
        [
            np.exp(-dist[r, a, b] / 800),
            aim[r, a, b],
            aim[r, b, a],
            h[r, -1, a, 7] / 5000,
            h[r, -1, b, 7] / 5000,
            h[r, -1, a, 13],
            d.seconds.to_numpy()[r] / 100,
            info["available"][r, 0, a, b],
            info["smoke"][r, 0, a, b],
            spot[r, -1, a, b],
            spot[r, -1, b, a],
            age < 1,
            age >= 18,
            age >= 20,
            actor,
            target,
            exchange,
            fire[r, -1, a] > 0,
            fire[r, -1, b] > 0,
        ]
    )
    rows = []
    for split in ("teams", "maps"):
        for mode, x in (
            ("history", base),
            ("center", np.column_stack([base, blast])),
            ("ray", np.column_stack([base, blast, near])),
        ):
            p = np.full(len(r), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                train = np.isin(r, tr)
                test = np.isin(r, te)
                if test.any():
                    p[test] = LogisticRegression(C=1, max_iter=300).fit(x[train], y[train]).predict_proba(x[test])[:, 1]
            assert np.isfinite(p[r < n]).all()
            loss = (p - y) ** 2
            if mode == "history":
                ref = loss
            for group, m in (
                ("all", r < n),
                ("none", ~blast),
                ("off", blast & ~near),
                ("near", near),
                ("middle_quiet", near & quiet & (age >= 1) & (age < 18)),
                ("old_near", (g["delay"][r, a, b] <= 128) & (g["distance"][r, a, b] <= 100)),
            ):
                u = m & (r < n)
                by = pd.Series((ref - loss)[u]).groupby(dev.series.to_numpy()[r[u]]).mean()
                rows.append(
                    dict(
                        split=split,
                        mode=mode,
                        group=group,
                        pairs=u.sum(),
                        windows=np.unique(r[u]).size,
                        series=len(by),
                        firearm=y[u].sum(),
                        other=other[u].sum(),
                        both=(y[u] & other[u]).sum(),
                        expected=p[u].mean(),
                        brier=loss[u].mean(),
                        gain=(ref - loss)[u].mean(),
                        better=(by > 0).sum(),
                    )
                )
    table = pd.DataFrame(rows)
    print(table[table.split == "maps"].to_string(index=False))
    table.to_csv(OUT / "blastgun.csv", index=False)


if __name__ == "__main__":
    main()
