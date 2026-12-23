"""A target-specific handoff after fresh gunfire. Restrict to one original
holder per shot. Select new ally using only +32 information. Report
first per round within each scope. Spectator review only."""

import numpy as np
import pandas as pd
from crocoiteonairpair16 import OUT, at, degrees, development, events, sample, score, units


def main():
    z = sample()
    d = development()[0]
    count = events(z)
    i = z["i"]
    idx = np.arange(len(i))
    x = at(z, 0)
    t = at(z, 32)
    alt = t.copy()
    alt[:, :, 3:5] = x[:, :, 3:5]

    def lock(a, h):
        seen = z["view"][idx, np.searchsorted(z["hs"], h), :, i] & (a[:, :, 14] <= 0)
        return np.where(seen, degrees(a)[idx, :, i], 181.0)

    old = lock(x, 0)
    now = lock(t, 32)
    fixed = lock(alt, 32)
    end = np.minimum(z["remaining"], z["plant"] - z["t"] - 1)
    keep = (end >= 32) & (t[idx, i, 5] > 0) & ((old <= 15).sum(1) == 1)
    r = idx[keep]
    u = old[r].argmin(1)
    src = i[r]
    alive = t[r, u, 5] > 0
    lost = now[r, u] > 15
    party = (np.arange(10) // 5 == u[:, None] // 5) & (np.arange(10) != u[:, None]) & (t[r, :, 5] > 0)
    eligible = party & (now[r] < 180)
    true = np.where(eligible, now[r], 181)
    save = np.where(eligible, fixed[r], 181)
    v = true.argmin(1)
    w = save.argmin(1)
    start = z["t"][r]
    horizon = np.minimum(128, end[r])
    base = 100 * z["r"][r].astype(np.int64)

    def pair(a, b):
        return (base + 10 * a + b) * 10**7 + start

    def actor(a):
        return (base + a) * 10**7 + start

    def hit(a):
        return count("pair", 32, horizon, pair(a, src)) > 0

    with np.load(OUT / "popfire-local.npz") as f:
        rr, tm, sh, vic, gun, kind, _ = f["events"].T
    gunfight = (kind == 1) & (gun == 1) & (sh >= 0) & (vic >= 0) & (sh // 5 != vic // 5)
    keys = np.sort((100 * rr[gunfight].astype(np.int64) + 10 * sh[gunfight] + vic[gunfight]) * 10**7 + tm[gunfight])

    def when(a, b):
        k = pair(a, b)
        return np.r_[keys, 10**18][np.searchsorted(keys, k)] - k

    kill = when(src, u)
    down = ~alive & (kill >= 0) & (kill <= 32)
    seen = eligible.any(1)
    clear = seen & lost
    clean = count("pair", -1, 32, pair(v, src)) == 0
    masks = dict(
        lost=lost,
        visible=clear,
        survived=clear & alive,
        killed=clear & down,
        clean=clear & clean,
        choice=clear & (eligible.sum(1) > 1),
    )
    ids, rid = np.unique(z["r"][r], return_inverse=True)
    from crocoiteonairpair16 import k as logs

    hits = logs.events()["pair"]
    rows = []
    for cut in (10, 15):

        def outcomes(a, angle, cut=cut):
            aim = angle.min(1) <= cut
            return np.c_[
                aim,
                aim & hit(a),
                aim & (when(a, src) > 32) & (when(a, src) <= horizon),
                aim & (count("dead", 32, horizon, actor(a)) > 0),
            ].astype(float)

        a, b = outcomes(v, true), outcomes(w, save)
        score(
            rows,
            d,
            units(dict(r=ids), rid, masks),
            "observed",
            "ally" + str(cut),
            dict(actual=a, frozen=b),
            ["aim", "hit", "kill", "die"],
            "frozen",
        )
        for scope, mask in masks.items():
            if scope == "lost":
                continue
            for name, allowed in dict(
                all=mask,
                aim=mask & (a[:, 0] > 0),
                away=mask & (a[:, 0] == 0),
                fresh=mask & (a[:, 0] > 0) & (b[:, 0] == 0),
            ).items():
                j = np.flatnonzero(allowed)
                j = j[np.unique(rid[j], return_index=True)[1]]
                if not len(j):
                    continue
                k = when(v, src)
                wins = d.win.to_numpy()[z["r"][r]] == (v < 5)
                follow = hit(v) & seen
                key = pair(v, src)
                wait = hits[np.searchsorted(hits, key + 32, "right").clip(max=len(hits) - 1)] - key - 32
                leads = wait[j[follow[j]]]
                rows.append(
                    dict(
                        panel="first",
                        scope=scope,
                        design=name,
                        cut=cut,
                        n=len(j),
                        hits=follow[j].sum(),
                        kills=((k > 32) & (k <= horizon) & seen)[j].sum(),
                        wins=wins[j].sum(),
                        lead=np.median(leads) if len(leads) else np.nan,
                    )
                )
                if cut == 10 and name == "aim" and scope == "killed":
                    for ix in (j[(k[j] > 32) & (k[j] <= horizon[j])], j[~follow[j]]):
                        for l in ix[:2]:
                            print(
                                d.iloc[z["r"][r[l]]][["demo", "round"]].tolist(),
                                start[l],
                                src[l],
                                u[l],
                                v[l],
                                true[l, v[l]],
                                kill[l],
                                k[l],
                                follow[l],
                                wait[l],
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoitereliefpass.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
