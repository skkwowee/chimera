"""Rank pairs on a quiet side by allied positions and prior motion only.

Use a half second of horizontal displacement and current XYZ separation.
Together maximizes the slower displacement times positive heading cosine.
Tight_together discounts it by exp(-distance/500). Both fall back to the
closest pair if no pair moves together. Fast uses the slower displacement
alone. Break exact ties in slot order. The moving subset requires both
to displace at least 50 units and direction cosine at least 0.5 within
500 units. All rules face the same windows for each comparison.

Each selected player's first future firearm discharge must be 32..192
ticks away. Early shots, deaths, and short rounds stay in the denominator.
Forecasts use spectator precision for allied position history, a proxy for
information plausibly available to players. No hearing, intent, same target
or value is inferred. Exploratory intervals resample whole series.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def candidates(h):
    n = len(h)
    live = (h[:, -1, :, 5] > 0).reshape(n, 2, 5)
    fired = np.load(OUT / "fireclock-local.npz")["counts"][:n, -1].reshape(n, 2, 5).any(2)
    r, side = np.where((live.sum(2) >= 2) & ~fired)
    slots = 5 * side[:, None] + np.arange(5)
    x = h[r[:, None], -1, slots, :3].astype(float)
    v = x[:, :, :2] - h[r[:, None], -2, slots, :2]
    speed = np.linalg.norm(v, axis=2)
    i, j = np.triu_indices(5, 1)
    valid = live[r, side][:, i] & live[r, side][:, j]
    gap = np.linalg.norm(x[:, i] - x[:, j], axis=2)
    slower = np.minimum(speed[:, i], speed[:, j])
    cosine = ((v[:, i] * v[:, j]).sum(2) / (speed[:, i] * speed[:, j]).clip(min=1e-10)).clip(-1, 1)
    together = slower * cosine.clip(min=0)

    def best(z):
        return np.where(valid, z, -np.inf).argmax(1)

    close = best(-gap)

    def moving(z):
        return np.where((valid & (z > 0)).any(1), best(z), close)

    picks = dict(
        closest=close,
        fast=moving(slower),
        together=moving(together),
        tight_together=moving(together * np.exp(-gap / 500)),
    )
    a = np.arange(len(r))
    assert all(valid[a, p].all() for p in picks.values())
    close_move = (valid & (gap <= 500) & (slower >= 50) & (cosine >= 0.5)).any(1)
    return r, side, slots, valid, picks, close_move


def main():
    dev = load_forecasts()[0]
    h = development()[1][: len(dev)]
    r, side, slots, valid, picks, close_move = candidates(h)
    frame = dev.iloc[r].reset_index(drop=True)
    rnd = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy() * 2 + side
    order = np.argsort(frame.seconds.to_numpy(), kind="stable")
    series = frame.series.to_numpy()
    first = np.load(OUT / "nextfire-local.npy", mmap_mode="r")[r[:, None], slots]
    i, j = np.triu_indices(5, 1)
    ok = (first >= 32) & (first <= 192)
    both = ok[:, i] & ok[:, j]
    assert not both[~valid].any()
    base = both.sum(1) / valid.sum(1)
    a = np.arange(len(r))
    ref = both[a, picks["closest"]].astype(float)
    out = []
    for scope, m in dict(
        all=r >= 0,
        choice=valid.sum(1) > 1,
        T=side == 0,
        CT=side == 1,
        close_moving=close_move,
        close_moving_choice=close_move & (valid.sum(1) > 1),
    ).items():
        ranked = order[m[order]]
        first_rows = ranked[np.unique(rnd[ranked], return_index=True)[1]]
        for unit, u in dict(window=np.flatnonzero(m), first=first_rows).items():
            for model, p in picks.items():
                shot = first[u]
                t1 = shot[np.arange(len(u)), i[p[u]]]
                t2 = shot[np.arange(len(u)), j[p[u]]]
                hit = both[u, p[u]]
                diff = hit - ref[u]
                by = pd.Series(diff).groupby(series[u]).agg(["sum", "size"]).to_numpy()
                draws = np.random.default_rng(16).integers(0, len(by), size=(4000, len(by)))
                num, den = by[draws].sum(1).T
                lo, hi = np.quantile(num / den, [0.025, 0.975])
                out.append(
                    dict(
                        scope=scope,
                        unit=unit,
                        model=model,
                        windows=len(u),
                        side_rounds=np.unique(rnd[u]).size,
                        series=len(by),
                        possible=both[u].any(1).sum(),
                        hits=hit.sum(),
                        false_alerts=(~hit).sum(),
                        precision=hit.mean(),
                        uniform=base[u].mean(),
                        closest=ref[u].mean(),
                        early=(((t1 > 0) & (t1 < 32)) | ((t2 > 0) & (t2 < 32))).sum(),
                        no_shot_by_either=((t1 == 0) & (t2 == 0)).sum(),
                        median_first_s=np.median(np.minimum(t1, t2)[hit]) / 64 if hit.any() else np.nan,
                        within_half_second=(hit & (abs(t1 - t2) <= 32)).sum(),
                        changed=(p[u] != picks["closest"][u]).sum(),
                        gained=(diff > 0).sum(),
                        lost=(diff < 0).sum(),
                        gain=diff.mean(),
                        lower=lo,
                        upper=hi,
                        positive_series=(by[:, 0] > 0).sum(),
                    )
                )
    tab = pd.DataFrame(out)
    tab.to_csv(OUT / "duosafe.csv", index=False)
    print(
        tab.query("scope in ['all','close_moving_choice']")[
            [
                "scope",
                "unit",
                "model",
                "windows",
                "hits",
                "precision",
                "uniform",
                "changed",
                "gained",
                "lost",
                "gain",
                "lower",
                "upper",
                "positive_series",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
