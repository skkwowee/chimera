"""Bastnasite. Call a gun killer, victim and time interval at injury.

Select the first threshold crossing per round for each filter.
An independent fight can resolve earlier. Label exact time misses,
trade at the return tick and observed round result after selection.
All ten slots, spectator development only, 64 ticks per second.
"""

import numpy as np
import pandas as pd
from allanitescore16 import OUT, K, V, bank, read, v
from bastnasitebay16 import path as bay
from bastnasiteclock16 import EDGES, path
from bastnasitenet16 import path as learned
from bastnasitetime16 import labels


def calls():
    z = bank()
    t = z["t"]
    q = read(z, "strict", "integrate", path)
    z["p"] = q
    z["base"] = read(z, "strict", "post", path)
    with np.load(bay("strict")) as f:
        np.testing.assert_array_equal(t["e"], f["e"])
        z["price"] = (read(z, "strict", "learn", learned)["count"] * f["cost"]).sum(1)
        z["original"] = f["bay"]
    n = len(z["r"])
    y = labels(z).reshape(n, 50, 4)
    prob = q["time"].reshape(n, 50, 4)
    comp = z["base"]["time"].reshape(n, 50, 4)
    live = t["live"][:, V] & t["live"][:, K]
    clear = t["geom"][:, 3, K, V, 3]
    if clear.shape != live.shape:
        clear = clear.T
    unseen = clear == 0
    assert not prob[~live].any()
    for name, cut, allow, bins in [
        ("any", 0.30, live, [0, 1, 2, 3]),
        ("late", 0.09, live, [3]),
        ("blocked", 0.08, live & unseen, [2, 3]),
        ("immediate", 0.20, live, [0]),
    ]:
        use = allow[..., None] & np.isin(np.arange(4), bins)
        p = np.where(use, prob, -1).reshape(n, -1)
        b = np.where(use, comp, -1).reshape(n, -1)
        ids = np.flatnonzero(p.max(1) >= cut)
        ix = ids[v.first(z["r"][ids], t["clock"][ids], p.max(1)[ids])]
        best = p[ix].argmax(1)
        reference = b[ix].argmax(1)
        edge, win = np.divmod(best, 4)
        victim, actor = V[edge], K[edge]
        ok = y[ix, edge, win] > 0
        same = y[ix, edge].sum(1) > 0
        old = y.reshape(n, -1)[ix, reference] > 0
        dt = t["dt"][ix, victim]
        assert (np.searchsorted(EDGES, dt[ok]) == win[ok]).all()
        yield dict(
            z=z,
            key=name,
            cut=cut,
            eligible=np.unique(z["r"][allow.any(1)]).size,
            rows=ix,
            i=actor,
            j=victim,
            edge=edge,
            bin=win,
            p=prob[ix, edge, win],
            q=comp[ix, edge, win],
            any=prob[ix, edge].sum(1),
            ok=ok,
            same=same,
            prev=old,
            dt=dt,
            traded=z["labels"]["returned"][ix, edge],
            won=(t["won"][ix] > 0) == (actor < 5),
        )


def main():
    out = []
    for g in calls():
        ok = g["ok"]
        hits = ok.sum()
        lead = g["dt"][ok]
        q = g["prev"]
        out.append(
            dict(
                task=g["key"],
                cut=g["cut"],
                rounds=g["eligible"],
                calls=len(ok),
                coverage=len(ok) / g["eligible"],
                hits=hits,
                miss=(~ok).sum(),
                pred=g["p"].mean(),
                rate=ok.mean(),
                pair=g["same"].sum(),
                old=q.sum(),
                gained=(ok & ~q).sum(),
                lost=(q & ~ok).sum(),
                lead=np.median(lead) / 64,
                half=(lead >= 32).sum(),
                second=(lead >= 64).sum(),
                traded=(ok & g["traded"]).sum(),
                won=(ok & g["won"]).sum(),
            )
        )
    df = pd.DataFrame(out)
    df.to_csv(OUT / "bastnasitecalls.csv", index=False, float_format="%.9f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
