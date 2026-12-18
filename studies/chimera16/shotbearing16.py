"""Matched turns around exposure, split by firing and damage.

Fireclock contains four half-second bins ending at frames 5 through 8.
Consider onsets 5 and 6 only so both the half second ending at onset
and the following one are covered. Measure turns relative to frozen
bearings. Compare earlier pre-onset turns (before the matching window)
as a timing placebo. The firing player may not have been audible.
"""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts


def angle(x, y):
    return np.rad2deg(np.arccos((x * y).sum(-1).clip(-1, 1)))


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    d, h, _, _ = development()
    np.testing.assert_array_equal(dev.win, d.win[:n])
    hist = h[:n, -9:]
    live = hist[..., 5] > 0
    side = np.arange(10) // 5
    view = np.load(OUT / "pastview-local.npz")["possible"][:n]
    view &= live[..., None] & live[:, :, None, :] & (side[:, None] != side)
    incoming = view.any(2)
    prior = np.maximum.accumulate(incoming | view.any(3), axis=1)
    onset = incoming.argmax(1)
    r, a = np.where((onset >= 5) & (onset <= 6))
    t = onset[r, a]
    src = view[r, t, :, a]
    e = src.argmax(1)
    ok = (src.sum(1) == 1) & ~prior[r, t - 1, e]
    quiet = live[r, t] & ~prior[r, t]
    ally = side == side[a, None]
    g, b = np.where((ok & (quiet & ~ally).any(1))[:, None] & quiet & ally)
    r, t, a, e = r[g], t[g], a[g], e[g]
    allowed = quiet[g] & ~ally[g]
    links = np.load(DEST / "contact_local.npy", mmap_mode="r")
    # Bins ending at onset and the next half second.
    hit = (links[r, t + 7, e, a] > 0) | (links[r, t + 8, e, a] > 0)
    hidden = ~view[r, t, :, e].any(1) & ~view[r, t + 1, :, e].any(1)
    reciprocal = view[r, t, a, e]
    ix = np.arange(len(r))
    x = hist[r, t]
    eye = x[ix, b, :3].copy()
    eye[:, 2] += 64 - 18 * x[ix, b, 11]
    body = x[..., :3].copy()
    body[..., 2] += 45 - 14 * x[..., 11]
    delta = body - eye[:, None]
    dist = np.linalg.norm(delta, axis=-1).clip(min=1)
    unit = delta / dist[..., None]

    def facing(frame):
        yaw, pitch = np.deg2rad(hist[r, frame, b, 3:5]).T
        direction = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 1)
        return angle(unit, direction[:, None])

    start = facing(t)
    trend = facing(t - 2) - start
    gap = abs(start - start[ix, e, None])
    drift = abs(trend - trend[ix, e, None])
    radius = abs(np.log(dist / dist[ix, e, None]))
    sep = angle(unit, unit[ix, e, None])
    cost = gap / 15 + drift / 10 + radius / np.log(2)
    match = allowed & (gap <= 15) & (drift <= 10) & (radius <= np.log(2))
    early = facing(np.maximum(t - 4, 0)) - facing(t - 2)
    fire = np.load(OUT / "fireclock-local.npz")["counts"]

    def fired(slot):
        return (fire[r, t - 5, slot] > 0) | (fire[r, t - 4, slot] > 0)

    gun = fired(e)
    ally_gun = fired(a)
    before = fire[r, t - 5, e] > 0
    after = fire[r, t - 4, e] > 0
    rows = []
    for name, mask in [
        ("matched", match),
        ("separated", match & (sep >= 20)),
        ("strict", match & (sep >= 20) & (gap <= 8) & (drift <= 5)),
    ]:
        f = np.where(mask, cost, np.inf).argmin(1)
        other = fired(f)
        risk = mask.any(1)
        gain = start - facing(t + 2)
        half = start - facing(t + 1)
        prehalf = facing(t - 4) - facing(t - 3)
        alive = live[r, t + 2, b]
        for group, subset in [
            ("all", risk),
            ("fire", gun),
            ("no_fire", ~gun),
            ("hit", hit),
            ("no_hit", ~hit),
            ("fire_hit", gun & hit),
            ("fire_no_hit", gun & ~hit),
            ("no_fire_no_hit", ~gun & ~hit),
            ("fire_only_enemy", gun & ~other & ~ally_gun),
            ("fire_only_ally", ~gun & ~other & ally_gun),
            ("fire_only_other", ~gun & other & ~ally_gun),
            ("none", ~gun & ~ally_gun & ~other & ~hit),
            ("early_fire", before),
            ("late_fire", ~before & after),
            ("hidden_fire", hidden & gun),
            ("hidden_no_fire", hidden & ~gun),
            ("returned_fire", reciprocal & gun),
            ("returned_no_fire", reciprocal & ~gun),
            ("quiet_fire", gun & ~prior[r, t + 2, b]),
            ("quiet_no_fire", ~gun & ~prior[r, t + 2, b]),
            ("near_fire", gun & (dist[ix, e] <= 1000)),
            ("far_fire", gun & (dist[ix, e] > 1000)),
        ]:
            use = risk & subset & alive
            i = ix[use]
            if not len(i):
                continue

            def diff(x, i=i, f=f, e=e):
                return x[i, e[i]] - x[i, f[i]]

            response = diff(gain)
            placebo = diff(early)
            change = response - placebo
            by = pd.Series(change).groupby(dev.series.to_numpy()[r[i]]).mean()
            rows.append(
                dict(
                    sample=name,
                    group=group,
                    comparisons=len(i),
                    responder_deaths=(risk & subset & ~alive).sum(),
                    windows=np.unique(r[i]).size,
                    series=len(by),
                    positive_series=(by > 0).sum(),
                    fired=gun[i].sum(),
                    hits=hit[i].sum(),
                    other_fired=other[i].sum(),
                    ally_fired=ally_gun[i].sum(),
                    early_half=diff(prehalf).mean(),
                    post_half=diff(half).mean(),
                    prior=diff(trend).mean(),
                    placebo=placebo.mean(),
                    enemy_gain=gain[i, e[i]].mean(),
                    other_gain=gain[i, f[i]].mean(),
                    gap=response.mean(),
                    change=change.mean(),
                    window_change=pd.Series(change).groupby(r[i]).mean().mean(),
                )
            )
    result = pd.DataFrame(rows)
    print(result[result["sample"] == "separated"].round(2).to_string(index=False))
    result.to_csv(OUT / "shotbearing.csv", index=False)


if __name__ == "__main__":
    main()
