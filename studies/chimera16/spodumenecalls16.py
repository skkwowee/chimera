"""Spodumene. First intervention or trade call per round on held development clocks.

Lead ends at the attacker's death for intervention or the victim's
death for trade. Quiet lead also stops on either duelist's next shot
or any living teammate of the victim firing. Two seconds at 64 Hz.
"""

import numpy as np
import pandas as pd
from allanitescore16 import v
from monaziteear16 import EARLY, REV, START
from monazitenet16 import read as weapons
from prehnitescore16 import price
from spodumenerole16 import OUT, data, observed, pair, path, prepare, read, refit


def calls():
    z = data()
    t = z["t"]
    d = observed(z)
    valid = d["masks"]["wounded"]
    p = read(z, "strict", "chain", path)
    pred = refit(z, d, prepare(z, d, ("local",)), "strict", p)
    y = pair(z, d, p)[2]
    z["p"] = p
    z["open"] = pred["local"]
    z["item"] = weapons(t)[1][:, 1]
    table, _, z["original"] = price(z, "strict")
    z["price"] = (p["count"] * table).sum(1)
    with np.load(EARLY) as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        z["shot"] = f["event"][:, 0, :, 0]
        z["hurt"] = f["event"][:, 0, :, 1]
    with np.load(START) as f:
        z["hit"] = f["duel"][:, REV]
    for key, cut, cols in [("shield", 0.15, [0, 1]), ("trade", 0.20, [2]), ("either", 0.25, [0, 1, 2])]:
        score = pred["local"][:, cols].sum(1)
        rows = valid[score[valid] >= cut]
        ix = rows[v.first(z["r"][rows], t["clock"][rows], score[rows])]
        edge = d["edge"][ix]
        i, j = t["threat"][ix], t["hero"][ix]
        ok = y[ix][:, cols].sum(1).astype(bool)
        trade = y[ix, 2].astype(bool)
        tick = t["dt"][ix, np.where(trade, j, i)]
        before = np.minimum(z["shot"][ix, i], np.where(t["live"][ix, :5], z["shot"][ix, :5], 999).min(1))
        assert (tick[ok] <= 128).all() and (tick[ok] > 0).all()
        yield dict(
            key=key,
            z=z,
            cut=cut,
            rows=ix,
            edge=edge,
            i=i,
            j=j,
            rounds=np.unique(z["r"][valid]).size,
            p=score[ix],
            previous=pred["general"][ix][:, cols].sum(1),
            ok=ok,
            tick=tick,
            before=before,
            trade=trade,
            won=z["y"][ix] > 0,
        )


def main():
    out = []
    for g in calls():
        ok = g["ok"]
        lead = g["tick"][ok]
        first = g["before"][ok]
        out.append(
            dict(
                task=g["key"],
                eligible=g["rounds"],
                cut=g["cut"],
                calls=len(ok),
                coverage=len(ok) / g["rounds"],
                hits=ok.sum(),
                miss=(~ok).sum(),
                rate=ok.mean(),
                pred=g["p"].mean(),
                general=g["previous"].mean(),
                median=np.median(lead) / 64,
                half=(lead >= 32).sum(),
                second=(lead >= 64).sum(),
                quiet_half=(np.minimum(lead, first) >= 32).sum(),
                quiet_second=(np.minimum(lead, first) >= 64).sum(),
                traded=g["trade"][ok].sum(),
                target_win=g["won"][ok].sum(),
            )
        )
    df = pd.DataFrame(out)
    df.to_csv(OUT / "spodumenecalls.csv", index=False, float_format="%.9f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
