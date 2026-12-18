"""Turn toward the enemy exposing a teammate versus an uninvolved enemy.

At the first incoming sight of teammate A in nine frames, require a single
source E, quiet previously, and a responder B and alternative enemy F with
no sight either way through onset. Use B's historical rotations against
onset bearings fixed in world space. Targets may subsequently die. Neither
potential sight nor shared geometry identifies communication or intention.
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
    r, a = np.where((onset >= 2) & (onset <= 6))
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
    victim_quiet = ~prior[r, t - 1, a]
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
    mate = angle(unit, unit[ix, a, None])
    cost = gap / 15 + drift / 10 + radius / np.log(2)
    match = allowed & (gap <= 15) & (drift <= 10) & (radius <= np.log(2))
    early = facing(np.maximum(t - 4, 0)) - facing(t - 2)
    rows = []
    for lag in (1, 2, 4):
        end = np.minimum(8, t + lag)
        gain = start - facing(end)
        survives = live[r, end, b]
        for name, mask in [
            ("any", allowed),
            ("matched", match),
            ("separated", match & (sep >= 20)),
            ("hit", match & (sep >= 20) & hit[:, None]),
            ("no_hit", match & (sep >= 20) & ~hit[:, None]),
            ("hidden_hit", match & (sep >= 20) & (hidden & hit)[:, None]),
            ("hidden_no_hit", match & (sep >= 20) & (hidden & ~hit)[:, None]),
            ("returned", match & (sep >= 20) & reciprocal[:, None]),
            ("oneway", match & (sep >= 20) & ~reciprocal[:, None]),
            ("fresh_returned", match & (sep >= 20) & (victim_quiet & reciprocal)[:, None]),
            ("fresh_oneway", match & (sep >= 20) & (victim_quiet & ~reciprocal)[:, None]),
            ("separated_early", match & (sep >= 20) & (t[:, None] >= 4)),
            ("separated_no_deaths", match & (sep >= 20) & (live[r, t] == live[r, end]).all(1)[:, None]),
            ("separated_quiet", match & (sep >= 20) & ~prior[r, end, b, None]),
            ("separated_mate", match & (sep >= 20) & (abs(mate - mate[ix, e, None]) <= 10)),
            ("separated_away", match & (sep >= 20) & (mate <= mate[ix, e, None])),
            ("separated_strict", match & (sep >= 20) & (gap <= 8) & (drift <= 5)),
            ("strict", match & (gap <= 8) & (drift <= 5)),
            ("quiet_responder", match & ~prior[r, end, b, None]),
            ("both_survive", match),
            ("mate_angle", match & (abs(mate - mate[ix, e, None]) <= 10)),
            ("off_axis", match & (start > 15) & (start[ix, e, None] > 15)),
        ]:
            f = np.where(mask, cost, np.inf).argmin(1)
            risk = mask.any(1) & (t + lag <= 8)
            if name == "both_survive":
                risk &= live[r, end, e] & live[r, end, f]
            m = risk & survives
            i = ix[m]
            if not len(i):
                continue

            def diff(values, i=i, e=e, f=f):
                return values[i, e[i]] - values[i, f[i]]

            change = diff(gain)
            by = pd.Series(change).groupby(dev.series.to_numpy()[r[i]]).mean()
            rows.append(
                dict(
                    seconds=lag / 2,
                    group=name,
                    comparisons=len(i),
                    responder_deaths=(risk & ~survives).sum(),
                    windows=np.unique(r[i]).size,
                    series=len(by),
                    positive_series=(by > 0).sum(),
                    enemy_deaths=(~live[r[i], end[i], e[i]]).sum(),
                    ally_deaths=(~live[r[i], end[i], a[i]]).sum(),
                    separation=sep[i, f[i]].mean(),
                    start_gap=diff(start).mean(),
                    prior_gap=diff(trend).mean(),
                    early_gap=diff(early).mean() if (t[i] >= 4).all() else np.nan,
                    enemy_gain=gain[i, e[i]].mean(),
                    other_gain=gain[i, f[i]].mean(),
                    gap=change.mean(),
                    window_gap=pd.Series(change).groupby(r[i]).mean().mean(),
                    gain_over_5=(change > 5).sum(),
                    loss_over_5=(change < -5).sum(),
                )
            )
    out = pd.DataFrame(rows)
    print(out.round(2).to_string(index=False))
    out.to_csv(OUT / "contactbearing.csv", index=False)


if __name__ == "__main__":
    main()
