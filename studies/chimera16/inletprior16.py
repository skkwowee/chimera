"""Anonymous player form using only completed rounds in the current demo.

Work at the freeze-end roster. Past rounds are explicitly lower triangular
by round number, reset on a new demo and follow slots through side swaps.
Fit a baseline for each player's production given both buys on the outer
training group, including item mix, armor and pistol indicators. Subtract
its expectations before accumulating previous performance. Both the
earlier and current buys use the same reference fit. No identifiers are
predictors. Each held demo is excluded in full.

Pair initiative scores the first positive gun damage within each opposing
pair once per round. A tie gives zero. A trade is a gun kill on the
opposing gun killer of a teammate strictly inside the next 128 ticks or
at the deadline. Attribute at most one return per kill, to the latest
victim. Step activity is anonymous and discounts friendly bins. Activity
and success after a step are summed over earlier quiet preplant pauses.
Recorded cues are opportunities and cannot establish hearing.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from history16 import OUT, development, load_forecasts
from reefgrid16 import read as roster
from strandfit16 import SPLITS
from volleyfirst16 import folds

NAMES = [
    "win",
    "hp",
    "frag",
    "first",
    "opening",
    "trade",
    "unanswered",
    "utility",
    "volume",
    "dealt",
    "lost",
    "step",
    "fire",
    "death",
    "both",
    "turn",
]


def read():
    with np.load(OUT / "inletprior-local.npz") as z:
        return dict(z)


def baseline(d, r):
    buy = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[r, 0].astype(float)

    def side(a):
        mu = a.reshape(-1, 2, 5, a.shape[2]).mean(2)
        return np.concatenate([mu, mu[:, ::-1]], axis=2).repeat(5, axis=1)

    gear = buy[:, :, 2] / 5000
    armor = buy[:, :, 1] / 100
    weapon = buy[:, :, 12:16]
    eq = np.dstack(
        [gear, gear**2, armor, buy[:, :, 4], weapon[:, :, 0], weapon[:, :, 1:].sum(2), buy[:, :, 7:12].sum(2) / 4]
    )
    mean = side(eq)
    gap = mean[:, :, 0] - mean[:, :, 7]
    team = np.broadcast_to((np.arange(10) < 5).astype(float), gear.shape)
    pistol = np.broadcast_to(d["round"].isin([1, 13]).to_numpy()[r, None], gear.shape)
    return np.dstack(
        [
            np.ones_like(gear) * 4,
            team,
            eq,
            mean,
            gap,
            gap * abs(gap),
            mean[:, :, 0] * mean[:, :, 7],
            gap * team,
            pistol,
            pistol * team,
            gear * gap,
            (gear < 0.3),
            (gear > 1),
        ]
    ).astype(float)


def production(d, r):
    n = len(r)
    events = np.load(OUT / "popfire-local.npz")["events"]
    row, tick, i, j, gun, kind, amount = events.T
    good = (i >= 0) & (j >= 0) & (i // 5 != j // 5)
    u = np.searchsorted(r, row)
    np.testing.assert_array_equal(r[u], row)
    gun = gun.astype(bool)
    damage = good & gun & (kind == 0) & (amount > 0)
    kill = good & gun & (kind == 1)

    def gather(who, amount):
        return np.bincount((u * 10 + who)[who >= 0], amount[who >= 0], minlength=n * 10).reshape(n, 10)

    def signed(amount):
        return gather(i, amount) - gather(j, amount)

    first = np.full((n, 10, 10), np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(first, (u[damage], i[damage], j[damage]), tick[damage])
    edges = (first < first.swapaxes(1, 2)).astype(float)
    init = edges.sum(2) - edges.sum(1)
    trade = np.zeros(len(row), bool)
    answered = np.zeros_like(trade)
    opening = np.zeros_like(trade)
    previous = {}
    for q in np.flatnonzero(kill):
        victims = previous.setdefault(row[q], [])
        if not victims or tick[victims[0]] == tick[q]:
            opening[q] = True
        for k in reversed(victims):
            if tick[q] - tick[k] > 128:
                break
            if tick[k] < tick[q] and i[k] == j[q]:
                trade[q] = answered[k] = True
                break
        victims.append(q)
    early = opening / np.bincount(u, opening, minlength=n)[u].clip(min=1)
    hp = amount.clip(0, 100) * damage / 100
    utility = amount.clip(0, 100) * good * (~gun) * (kind == 0) / 100
    win = (np.arange(10) < 5) == d.win.to_numpy()[r, None]
    with np.load(OUT / "bayview-local.npz") as z:
        # Only original event labels and cutoff indicators, never fitted values.
        q = z["quiet"] & z["now"]
        ix = np.searchsorted(r, z["r"], side="right") - 1

        def tally(y):
            return np.bincount(ix * 10 + z["i"], q * y, minlength=n * 10).reshape(n, 10)

        signals = [tally(np.ones(len(q))), *(tally(z[k]) for k in ["fire", "death", "join", "turn"])]
    result = np.stack(
        [
            win,
            signed(hp),
            signed(kill),
            init,
            signed(early),
            signed(trade),
            signed(kill & ~answered),
            signed(utility),
            edges.sum(1) + edges.sum(2),
            gather(i, hp),
            gather(j, hp),
            *signals,
        ],
        axis=2,
    ).astype(float)
    assert result.shape == (n, 10, len(NAMES))
    np.testing.assert_allclose(result[:, :, [1, 2, 3, 4, 5, 6, 7]].sum(1), 0, atol=1e-7)
    return result


def lag(frame, p, x):
    # Sum prior rounds with identity measured at each round's freeze.
    result = np.zeros_like(x, dtype=float)
    round_id = frame["round"].to_numpy()
    for ix in frame.groupby(["series", "demo"]).indices.values():
        seq = ix[np.argsort(round_id[ix])]
        assert (np.diff(round_id[seq]) > 0).all()
        j = np.argsort(p[seq], axis=1)
        a = x[seq[:, None], j]
        prior = np.cumsum(a, axis=0)
        result[seq[1:]] = prior[np.arange(len(seq) - 1)[:, None], p[seq[1:]]]
    return result


def setup(d):
    r = np.flatnonzero(~d.duplicated(["series", "demo", "round"]).to_numpy())
    f = d.iloc[r].reset_index(drop=True)
    p = roster()[r]
    x = baseline(d, r)
    y = production(d, r)
    n = lag(f, p, np.ones(y.shape[:2]))[:, 0]
    np.testing.assert_array_equal(n, f["round"].to_numpy() - 1)
    ax = lag(f, p, x)
    ay = lag(f, p, y)
    # Audit every chronological sum with explicit independent masking.
    keys = f.groupby(["series", "demo"]).ngroup().to_numpy()
    rnd = f["round"].to_numpy()
    for a in range(len(f)):
        rows = np.flatnonzero((keys == keys[a]) & (rnd < rnd[a]))
        j = np.argsort(p[rows], axis=1)[:, p[a]]
        np.testing.assert_allclose(y[rows[:, None], j].sum(0), ay[a], atol=1e-10)
    return dict(r=r, x=x, y=y, ax=ax, ay=ay, n=n)


def adjusted(z, a):
    x = z["x"][a].reshape(-1, z["x"].shape[2])
    y = z["y"][a].reshape(-1, len(NAMES))
    beta = np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * 24, x.T @ y)
    expected = z["x"] @ beta
    past = z["ay"] - z["ax"] @ beta
    return expected, past


def main():
    d = development()[0]
    z = setup(d)
    r = z["r"]
    np.savez(OUT / "inletprior-local.npz", **z)
    rows = []
    for s in SPLITS:
        use, groups = folds(d, r, len(load_forecasts()[0]), s)
        mean = np.zeros_like(z["y"])
        prior = np.zeros_like(mean)
        for a, b in groups:
            fit, hist = adjusted(z, a)
            mean[b] = fit[b]
            prior[b] = hist[b]
        m = use & (z["n"] > 0)
        frame = d.iloc[r[m]]
        prev = prior[m] / (20 + z["n"][m, None, None])

        def center(q):
            return q - q.reshape(len(q), 2, 5, -1).mean(2).repeat(5, axis=1)

        resid = z["y"][m] - mean[m]
        for scope, y, p in [
            ("all", resid, prev),
            ("personal", center(resid), center(prev)),
            ("team", resid - center(resid), prev - center(prev)),
        ]:
            var = (y**2).mean(1)
            gain = var - ((y - p) ** 2).mean(1)
            for j, name in enumerate(NAMES):
                if scope == "personal" and name == "win":
                    continue
                w = np.ones(len(frame)) / len(frame)
                rows.append(
                    dict(
                        split=s,
                        scope=scope,
                        task=name,
                        n=len(frame),
                        base=w @ var[:, j],
                        score=w @ (var[:, j] - gain[:, j]),
                        gain=w @ gain[:, j],
                        **compare(frame, gain[:, j], w),
                    )
                )
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "inletprior.csv", index=False)
    print(
        result.query("split=='strict' and scope=='personal'")[
            ["task", "base", "score", "gain", "series_low", "series_high"]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
