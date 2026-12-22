"""Variscite. How much lead is there before a pair starts shooting?

Evaluate first threshold crossings per round. Fight requires the first
opposing HP pair without direction. Pair also requires the right attacker.
Compare each policy's own threshold and the same clocks selected by
Meeting. For own rows gain is the hit rate. For same rows gain is the
change vs Meeting. Late forecasts a different endpoint. Extra controls change the ranking to late HP regardless of
earlier shots, or remove high scores with a shot or gun HP by either
named player within the prior half second. No use of future information
in alerting. Global silence and winner are diagnostics.
"""

import numpy as np
import pandas as pd
from variscitegate16 import path as gate
from variscitescore16 import (
    OUT,
    REV,
    SPLITS,
    K,
    V,
    bootstrap,
    contacts,
    development,
    first,
    load,
    read,
    targets,
    unordered,
)


def main():
    z, _ = load()
    t = targets(z)
    recent, nxt = contacts(z)
    d = development()[0]
    rows = []
    for s in SPLITS:
        bank = {}
        for key in ("meeting", "direct", "race") + (("quiet", "static", "still", "wrong") if s == "strict" else ()):
            i, q, _ = read(z, s, key)
            bank[key] = q[:, 2].sum(2)
            if key == "meeting":
                bank["late"] = q[:, 1:].sum((1, 3))
                bank["rested"] = bank[key] * ~(recent[i][:, V] | recent[i][:, K])
        for key in ("gate", "split") + (("cycle", "aux") if s == "strict" else ()):
            i, q, _ = read(z, s, key, gate)
            bank[key] = q[:, 2].sum(2)
        r = z["r"][i]
        clock = z["tick"][i]
        goal = t["edge"][i]
        main = t["phase"][i]
        for mode, cut in (("fight", 0.30), ("pair", 0.20), ("fight", 0.40), ("pair", 0.25)):
            shared = None
            for key, x in bank.items():
                p = unordered(x) if mode == "fight" else x
                best = p.argmax(1)
                prob = p.max(1)
                same = (goal == best) | ((goal == REV[best]) & (mode == "fight"))
                actual = same & (main == 2)
                ids = np.flatnonzero(prob >= cut)
                if not len(ids):
                    continue
                chosen = ids[first(r[ids], clock[ids], prob[ids])]
                if key == "meeting":
                    shared = chosen
                    base = actual[shared]
                for selection, g in (("own", chosen), ("same", shared)):
                    if len(g) < 10 or (selection == "same" and key == "rested"):
                        continue
                    stat = bootstrap(d, r[g])
                    h = g[actual[g]]
                    opp = (goal[g] == REV[best[g]]) & (mode == "pair") & (main[g] == 2)
                    short = (main[g] < 2) & same[g]
                    none = main[g] == 3
                    other = (~actual[g]) & ~(opp | short | none)
                    assert len(h) + opp.sum() + short.sum() + none.sum() + other.sum() == len(g)
                    shooter = V[goal[h]]
                    ahead = d.win.to_numpy()[r[h]] == (shooter < 5)
                    delta = actual[g].astype(float)
                    if selection == "same":
                        delta -= base
                    rows.append(
                        dict(
                            split=s,
                            mode=mode,
                            cut=cut,
                            model=key,
                            scope=selection,
                            n=len(g),
                            hits=len(h),
                            false=len(g) - len(h),
                            opposite=opp.sum(),
                            early=short.sum(),
                            other=other.sum(),
                            absent=none.sum(),
                            forecast=prob[g].mean(),
                            rate=actual[g].mean(),
                            global_quiet=(nxt[i[h]].min(1) >= 64).sum(),
                            median=np.median(t["lead"][i[h]]) / 64 if len(h) else np.nan,
                            converts=(t["end"][i[h]] >= 4).sum(),
                            won=ahead.sum(),
                            **stat(delta),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "variscitecalls.csv", index=False, float_format="%.10f")
    print(df.query("split=='strict' and mode=='fight' and cut==.3 and scope=='own'").to_string(index=False))


if __name__ == "__main__":
    main()
