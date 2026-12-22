"""Wavellite. Does the second camera suggestion name the interruption?

At each pause choose the highest clean matchup. On the 40 percent
fight rule, compare first calls per round with the Variscite global
rule and with Free. Test the 75 percent interruption rule on the top
pair, then the best other pair incident to either endpoint by Contest
probability of any mutual first HP within five seconds. This is a
ranking heuristic, not a forecast of conditional interruption odds.
The first cutoff uses only forecasts. All evaluations
use the full development clock. Ties with several other opponents
count as missed alternate names. Any includes later mutual damage
by +320 even after an earlier interruption.
"""

import numpy as np
import pandas as pd
from wavellitenet16 import OTHER
from wavellitescore16 import OUT, REV, SPLITS, bootstrap, development, earlier, event, first, gate, load, read, targets


def injury(z):
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    dt = np.full((len(z["r"]), 25), 321)
    lo, hi = np.searchsorted(ev[:, 0], [z["r"], z["r"] + 1])
    for j in np.flatnonzero(z["active"]):
        _, tick, a, b, w, k, hp = ev[lo[j] : hi[j]].T
        when = tick - z["tick"][j]
        good = (a >= 0) & (b >= 0) & (a // 5 != b // 5) & (k == 0) & (hp > 0) & (w > 0) & (when > 0) & (when <= 320)
        p = np.minimum(a, b) * 5 + np.maximum(a, b) % 5
        np.minimum.at(dt[j], p[good], when[good])
    return dt


def main():
    d = development()[0]
    z, _ = load()
    t = targets(z)
    dt = injury(z)
    rows = []
    for s in SPLITS:
        i, p, _ = read(z, s, "contest")
        _, q, _ = read(z, s, "free")
        j, r, _ = earlier(z, s, "gate", gate)
        np.testing.assert_array_equal(i, j)
        u = r[:, 2].sum(2)
        bank = dict(
            contest=event(p)[:, :, 2].sum((2, 3)), free=event(q)[:, :, 2].sum((2, 3)), wide=u[:, :25] + u[:, REV[:25]]
        )
        index = np.arange(len(i))
        r = z["r"][i]
        valid = t["valid"][i]
        top = bank["contest"].argmax(1)
        threat = p[index, top, 42:44].sum(1)
        e = event(p).sum((2, 3, 4)) * valid
        options = OTHER[top]
        other = options[index, e[index[:, None], options].argmax(1)]
        alternate = dt[i[:, None], options]
        first_time = alternate.min(1)
        external = (alternate == first_time[:, None]).sum(1) == 1
        actual = dt[i, top]
        conflict = (first_time <= actual) & (first_time < 321)
        np.testing.assert_array_equal(conflict, np.isin(t["phase"][i, top], [3, 4]))
        named = conflict & external & (dt[i, other] == first_time)
        at = t["phase"][i]
        for name, prob in [*bank.items(), ("interrupt", threat[:, None])]:
            best = top if name == "interrupt" else prob.argmax(1)
            cut = 0.75 if name == "interrupt" else 0.40
            ids = index[prob.max(1) >= cut]
            if not len(ids):
                continue
            own = ids[first(r[ids], z["tick"][i[ids]], prob.max(1)[ids])]
            if name == "contest":
                shared = own
            for scope, g in (("own", own), ("same", shared)):
                if scope == "same" and name == "interrupt":
                    continue
                pair = best[g]
                direct = at[g, pair] == 2
                ok = conflict[g] if name == "interrupt" else direct
                h = g[direct]
                true = best[h]
                first_global = (dt[i[h], true] == dt[i[h]].min(1)) & ((dt[i[h]] == dt[i[h], true, None]).sum(1) == 1)
                present = dt[i[g], pair] < 321
                stat = bootstrap(d, r[g])(ok.astype(float))
                rows.append(
                    dict(
                        split=s,
                        model=name,
                        scope=scope,
                        n=len(g),
                        hits=ok.sum(),
                        false=(~ok).sum(),
                        predicted=prob[g].max(1).mean(),
                        rate=ok.mean(),
                        low=stat["low"],
                        high=stat["high"],
                        clean=direct.sum(),
                        first_global=first_global.sum(),
                        any=present.sum(),
                        early=(at[g, pair] < 2).sum(),
                        interrupted=np.isin(at[g, pair], [3, 4]).sum(),
                        absent=(at[g, pair] == 5).sum(),
                        same_pair=(top[g] == pair).sum(),
                        alternate=named[g].sum() if name in ("contest", "interrupt") else -1,
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "wavellitecalls.csv", index=False, float_format="%.10f")
    print(df.query("split=='strict'").to_string(index=False))


if __name__ == "__main__":
    main()
