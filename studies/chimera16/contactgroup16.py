"""Same-responder movement toward frozen teammate positions after first exposure.

For each exposed teammate A, require the first incoming potential enemy sight
in nine historical samples with at least one second on each side. Choose one
alternative C per responder B, all on the same team, with B,C free of enemy
sight both ways from history start through onset. C minimizes distance and
prior-progress mismatch without future inputs. Freeze A,C at onset, retaining
their subsequent deaths. Only surviving B has measurable motion. This cannot
distinguish communication from shared tactics, map layout or other cues.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def comparisons(hist):
    n = len(hist)
    live = hist[..., 5] > 0
    pos = hist[..., :3]
    seen = np.load(OUT / "pastview-local.npz")["possible"][:n]
    side = np.arange(10) // 5
    seen &= live[..., None] & live[:, :, None, :] & (side[:, None] != side)
    incoming = seen.any(2)
    contact = incoming | seen.any(3)
    first = incoming.argmax(1)
    r, a = np.where((first >= 2) & (first <= 6))
    t = first[r, a]
    quiet = live[r, t] & ~np.maximum.accumulate(contact, axis=1)[r, t] & (side == side[a, None])
    assert not quiet[np.arange(len(a)), a].any()
    e, b = np.where(quiet & (quiet.sum(1, keepdims=True) >= 2))
    r, a, t = r[e], a[e], t[e]
    available = quiet[e] & (np.arange(10) != b[:, None])
    endpoints = pos[r, t]

    def distances(lag):
        return np.linalg.norm(endpoints - pos[r, t + lag, b, None, :], axis=-1)

    start = distances(0)
    prior = distances(-2) - start
    idx = np.arange(len(r))
    dx = abs(start - start[idx, a, None])
    dv = abs(prior - prior[idx, a, None])
    cost = dx / 300 + dv / 50
    match = available & (dx <= 300) & (dv <= 50)
    c = np.where(available, cost + 10 * ~match, np.inf).argmin(1)
    assert available[idx, c].all()
    matched = match[idx, c]
    unique = (incoming[r, t] & (side == side[a, None])).sum(1) == 1
    first_team = ~(np.maximum.accumulate(incoming, axis=1)[r, t - 1] & (side == side[a, None])).any(1)
    outgoing = seen[r, t, a].any(1)
    plant = hist[r, t, 0, 13] > 0
    early = distances(-np.minimum(4, t)) - distances(-2)
    return (
        r,
        a,
        b,
        c,
        t,
        matched,
        live,
        distances,
        start,
        prior,
        idx,
        dx,
        dv,
        unique,
        first_team,
        outgoing,
        plant,
        early,
        contact,
    )


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    np.testing.assert_array_equal(d.win[:n], dev.win)
    (
        r,
        a,
        b,
        c,
        t,
        matched,
        live,
        distances,
        start,
        prior,
        idx,
        dx,
        dv,
        unique,
        first_team,
        outgoing,
        plant,
        early,
        contact,
    ) = comparisons(h[:n, -9:])
    rows = []
    for lag in [2, 4]:
        complete = t + lag <= 8
        stop = np.minimum(t + lag, 8)
        alive = live[r, stop, b]
        focal = live[r, stop, a]
        other = live[r, stop, c]
        progress = start - distances(stop - t)
        for condition, m in [
            ("all", r >= 0),
            ("matched", matched),
            ("two_prior_seconds", matched & (t >= 4)),
            ("strict", matched & (dx[idx, c] <= 150) & (dv[idx, c] <= 20)),
            ("first_team", matched & unique & first_team),
            ("T", matched & (a < 5)),
            ("CT", matched & (a >= 5)),
            ("preplant", matched & ~plant),
            ("postplant", matched & plant),
            ("saw_enemy", matched & outgoing),
            ("no_return_view", matched & ~outgoing),
            ("both_survive", matched & focal & other),
            ("exposed_dies", matched & ~focal),
            ("quiet_responder", matched & ~np.maximum.accumulate(contact, axis=1)[r, stop, b]),
        ]:
            risk = complete & m
            use = risk & alive
            if not use.any():
                continue
            i = idx[use]
            x = progress[i, a[i]]
            y = progress[i, c[i]]
            pre = prior[i, a[i]] - prior[i, c[i]]
            delta = (x - y) / (lag / 2) - pre
            by = pd.Series(delta).groupby(dev.series.to_numpy()[r[i]]).mean()
            rows.append(
                dict(
                    seconds=lag / 2,
                    group=condition,
                    eligible=risk.sum(),
                    responder_deaths=(risk & ~alive).sum(),
                    comparisons=len(i),
                    exposed_deaths=(use & ~focal).sum(),
                    other_deaths=(use & ~other).sum(),
                    windows=np.unique(r[i]).size,
                    series=len(by),
                    positive_series=(by > 0).sum(),
                    exposed_range=start[i, a[i]].mean(),
                    other_range=start[i, c[i]].mean(),
                    prior_gap=pre.mean(),
                    earlier_gap=(early[i, a[i]] - early[i, c[i]]).mean() if (t[i] >= 4).all() else np.nan,
                    exposed_progress=x.mean(),
                    other_progress=y.mean(),
                    gap=(x - y).mean(),
                    change_per_second=delta.mean(),
                    window_change=pd.Series(delta).groupby(r[i]).mean().mean(),
                    exposed_50=(x > 50).sum(),
                    other_50=(y > 50).sum(),
                )
            )
    out = pd.DataFrame(rows)
    assert (out.eligible == out.responder_deaths + out.comparisons).all()
    out.to_csv(OUT / "contactgroup.csv", index=False)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
