"""Allanite. Freeze open fights and forecast the two players' fates.

At the first eligible call per round and filter, name the modal
outcome for the strongest directed line. Score the exact two-second
survival pattern regardless of who inflicted the deaths. Lead is to
the first death of either player among correct non-quiet calls.
Development spectator review only. Filters can overlap.
"""

import numpy as np
import pandas as pd
from allaniteledger16 import cached
from allanitescore16 import OUT, START, bank, groups, pair_law, read, select, v


def calls():
    z = bank()
    t = z["t"]
    r, i, j, y, _ = select(z)
    masks = groups(z)
    idx = np.where(i < 5, i * 5 + j % 5, j * 5 + i % 5)
    p = read(z, "strict", "bias")
    ref = read(z, "strict", "original")
    rates, direct = cached(z, "strict")
    win = (p["count"] * rates).sum(1)
    z.update(p=p, base=ref, price=win, direct=direct)
    with np.load(START) as f:
        z["killer"] = f["killer"]

    def law(o):
        q = pair_law(o)[r, idx].copy()
        q[i >= 5] = q[i >= 5][:, [0, 2, 1, 3]]
        return q

    a, b = law(p), law(ref)
    pred = a.argmax(1)
    old = b.argmax(1)
    for tag, cut in (("multiple", 0), ("separate", 0), ("shared", 0), ("active", 0.60)):
        choose = np.flatnonzero(np.isin(r, masks[tag]) & (a.max(1) >= cut))
        ids = r[choose]
        take = choose[v.first(z["r"][ids], t["clock"][ids], a.max(1)[choose])]
        rows = r[take]
        who = i[take]
        foe = j[take]
        lead = np.minimum(t["dt"][rows, who], t["dt"][rows, foe])
        assert np.array_equal(lead <= 128, y[take] != 0)
        yield dict(
            z=z,
            tag=tag,
            cut=cut,
            rounds=np.unique(z["r"][masks[tag]]).size,
            rows=rows,
            i=who,
            j=foe,
            p=a[take],
            q=b[take],
            label=y[take],
            pick=pred[take],
            ok=pred[take] == y[take],
            prev=old[take] == y[take],
            lead=lead,
        )


def main():
    out = []
    for g in calls():
        z, r = g["z"], g["rows"]
        hit = g["ok"]
        lead = g["lead"][hit & (g["pick"] != 0)]
        victim = z["t"]["hero"][r]
        attacker = z["t"]["threat"][r]
        same = ((g["i"] == attacker) & (g["j"] == victim)) | ((g["j"] == attacker) & (g["i"] == victim))
        out.append(
            dict(
                task=g["tag"],
                cut=g["cut"],
                rounds=g["rounds"],
                calls=len(hit),
                hits=hit.sum(),
                miss=(~hit).sum(),
                coverage=len(hit) / g["rounds"],
                rate=hit.mean(),
                pred=g["p"].max(1).mean(),
                old=g["prev"].sum(),
                gain=(hit & ~g["prev"]).sum(),
                lost=(~hit & g["prev"]).sum(),
                same=same.sum(),
                events=len(lead),
                median=np.median(lead) / 64,
                half=(lead >= 32).sum(),
                second=(lead >= 64).sum(),
                none=(g["label"] == 0).sum(),
                none_est=g["p"][:, 0].mean(),
                won=z["y"][r].mean(),
                price=z["price"][r].mean(),
            )
        )
    frame = pd.DataFrame(out)
    frame.to_csv(OUT / "allanitecalls.csv", index=False, float_format="%.9f")
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
