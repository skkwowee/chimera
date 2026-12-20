"""Does the original duel continue before the shooter engages a helper?

Spaced development injuries. Count earlier untied firearm injuries in
-32..-1 and read victim HP at -1. For outcomes the cached reply/incoming
channels include tied subsequent firearm injuries. The victim slot gives
the original duel and nonvictim slots give helper exchanges. Both can
occur in +1..32. No conditioning on death, later HP or round duration.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    z = dict(np.load(OUT / "allhit-local.npz"))
    d = load_forecasts()[0]
    r, t, i, j = [z[key].astype(int) for key in ("r", "tick", "i", "j")]
    assert ((r >= 0) & (r < len(d))).all()
    counts = np.zeros((len(t), 3), int)
    for idx in pd.Series(r).groupby(r).indices.values():
        gap = t[idx, None] - t[idx]
        before = (gap >= 1) & (gap <= 32)
        victim = before & (j[idx, None] == j[idx])
        pair = victim & (i[idx, None] == i[idx])
        counts[idx] = np.column_stack([m.sum(1) for m in (before, victim, pair)])
    p = np.load(OUT / "allspace-maps-local.npz")
    ev, k, rev, start, keep = [p[x] for x in ("ev", "k", "rev", "start", "keep")]

    def lags(key):
        return np.minimum.reduceat(z[key][ev[rev], k], start), z[key][ev, j[ev]]

    hit, back = lags("reply")
    loss, again = lags("incoming")
    duel = np.minimum(again, back)
    helper = np.minimum(hit, loss)
    hp = z["pose"][ev, 0, j[ev], 5]
    assert (hp > 0).all() and keep.sum() == 4434 and ((hit < loss) & keep).sum() == 176
    scopes = dict(all=keep)
    for split in ("teams", "maps"):
        q = np.load(OUT / f"allspace-{split}-local.npz")
        for key in ("ev", "k", "rev", "start", "keep"):
            np.testing.assert_array_equal(q[key], p[key])
        scopes[split] = keep & (np.maximum.reduceat(q["sequence"], start) >= 0.2)
    history = dict(all=keep)
    for name, prior in zip(("any", "victim", "pair"), counts[ev].T, strict=True):
        history[name + "_0"] = prior == 0
        history[name + "_1"] = prior == 1
        history[name + "_2plus"] = prior >= 2
    rows = []
    for scope, select in scopes.items():
        for prior, m in history.items():
            for band, b in dict(all=keep, low=hp <= 40, mid=(hp > 40) & (hp < 100), full=hp == 100).items():
                use = select & m & b
                if not use.any():
                    continue
                u, v = duel[use], helper[use]
                rows.append(
                    dict(
                        scope=scope,
                        prior=prior,
                        hp=band,
                        n=len(u),
                        rounds=np.unique(r[ev[use]]).size,
                        mean_hp=hp[use].mean(),
                        shooter_hits_victim=(again[use] < 33).sum(),
                        victim_hits_shooter=(back[use] < 33).sum(),
                        only_duel=((u < 33) & (v == 33)).sum(),
                        only_helper=((v < 33) & (u == 33)).sum(),
                        both=((u < 33) & (v < 33)).sum(),
                        neither=((u == 33) & (v == 33)).sum(),
                        duel_first=(u < v).sum(),
                        helper_first=(v < u).sum(),
                        tie=((v == u) & (v < 33)).sum(),
                        duel_rate=(u < 33).mean(),
                        helper_rate=(v < 33).mean(),
                        helper_beats_shooter=(hit[use] < loss[use]).sum(),
                        helper_beats_both=((hit[use] < loss[use]) & (v < u)).sum(),
                        short=(z["remaining"][ev[use]] < 32).sum(),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "allcontinue.csv", index=False)
    print(
        out.query("scope!='teams' and ((prior=='all') or (hp=='all' and prior.str.startswith('victim')))")
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
