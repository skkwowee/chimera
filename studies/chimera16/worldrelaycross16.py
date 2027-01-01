"""Retrospective opposing cover among observed firearm returns. Development only."""

import numpy as np
import pandas as pd
from worldrelaytrade16 import OUT, data, degrees, rays, read
from worldrelaywait16 import updates


def run():
    d, _, _, lead, who, response, m, _, i, j, *_ = data(actors=True)
    active, _ = updates(d, lead, m, i, j)
    r = np.flatnonzero(active & (who >= 0))
    assert active.sum() == 3158 and len(r) == 721
    z = read()
    src = d.source_row.to_numpy()[r]
    trader = who[r]
    end = z["remaining"][src] - 8 - response[r]
    assert (end >= 0).all()
    killed = np.zeros(len(r), bool)
    enemy = np.full(len(r), -1)
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    for k, h in enumerate(r):
        lo, hi = np.searchsorted(log[:, 0], [d.key.iloc[h], d.key.iloc[h] + 1])
        _, tick, a, v, gun, kind, _ = log[lo:hi].T
        dt = tick - d.clock.iloc[h] - response[h]
        death = (kind == 1) & (v == trader[k]) & (dt >= 0) & (dt <= min(64, end[k]))
        if death.any():
            u = np.flatnonzero(death).item()
            killed[k] = True
            if gun[u] and 0 <= a[u] < 10 and a[u] // 5 == i[h] // 5:
                enemy[k] = a[u]
    early = (end < 64) & ~killed
    series = np.unique(d.series.to_numpy()[r], return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(series.max() + 1, size=(3000, series.max() + 1))
    rows = []
    t = np.arange(len(r))
    for stage, offset in [
        ("first", lead[r]),
        ("minus32", response[r] - 32),
        ("minus16", response[r] - 16),
        ("return", response[r]),
    ]:
        idx = np.searchsorted(z["off"], offset + 8, side="right") - 1
        h = z["off"][idx]
        lag = offset + 8 - h
        assert (lag >= 0).all()
        pose = z["x"][src, idx]
        assert (pose[t, trader, 5] > 0).all()
        wall, smoke = rays(d.iloc[r].reset_index(drop=True), pose, (z["tick"][src] + h - z["start"][src]) / 64)
        live = (pose[:, :, 5] > 0) & (np.arange(10) // 5 == i[r, None] // 5) & (np.arange(10) != i[r, None])
        access = live & wall[t, :, trader] & ~smoke[t, :, trader] & (pose[:, :, 14] < 0.1)
        angle = degrees(pose)[t, :, trader]
        for rule, mask in [("access", access), ("aim16", access & (angle <= 16))]:
            exposed = mask.any(1)
            matched = (enemy >= 0) & mask[t, enemy.clip(min=0)]

            def rate(sel):
                den = np.bincount(series, weights=sel, minlength=sample.shape[1])[sample].sum(1)
                num = np.bincount(series, weights=sel & killed, minlength=sample.shape[1])[sample].sum(1)
                return num / np.maximum(den, 1)

            diff = rate(exposed) - rate(~exposed)
            for flag, sel in [(1, exposed), (0, ~exposed)]:
                rows.append(
                    dict(
                        stage=stage,
                        rule=rule,
                        exposed=flag,
                        n=sel.sum(),
                        deaths=sum(sel & killed),
                        gun=sum(sel & (enemy >= 0)),
                        matched=sum(sel & matched),
                        early=sum(sel & early),
                        survive=sum(sel & ~early & ~killed),
                        median_lag=np.median(lag[sel]),
                        risk=killed[sel].mean(),
                        gap_low=np.quantile(diff, 0.025),
                        gap_high=np.quantile(diff, 0.975),
                    )
                )
    out = pd.DataFrame(rows)
    assert (out.deaths + out.early + out.survive == out.n).all()
    print(out.to_string(index=False))
    out.to_csv(OUT / "worldrelaycross16_counts.csv", index=False, float_format="%.7f")


if __name__ == "__main__":
    run()
