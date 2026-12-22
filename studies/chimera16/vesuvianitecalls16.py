"""Vesuvianite. Forecast all three players in a gun trade.

First threshold crossing per development round, then highest triple
probability. Times start at the +32 pause. A call requires the exact
first victim, killer and trader within two seconds. Each miss is
classified using observed outcomes only after selection. Replay only.
"""

import numpy as np
import pandas as pd
from anorthitecalls16 import pairprob
from axinitepair16 import J
from scapoliteconvert16 import common, conversion, marked, prices
from scapolitescore16 import OUT, data, forecast, outcomes
from vesuvianitenet16 import CACHE, path, read

I = np.arange(10)
K = 5 * (I // 5)[:, None] + np.arange(5)


def lists():
    z = data()
    p = read(z, path("strict", "fresh"))
    t = forecast(p)
    y = outcomes(z)
    ref = forecast(read(z, path("strict", "here")))
    with np.load(CACHE / "vesuvianiteview-safe-local.npz") as f:
        m = f["age"] == 32
        for key in ("r", "v", "tick"):
            np.testing.assert_array_equal(f[key][m], z[key])
        z["static"] = f["here"][m, ..., 1]
        z["moving"] = f["fresh"][m, ..., 1]
    shift = z["moving"] - z["static"]
    z["opening"] = shift.max(2)
    first = pairprob(p[:, :, :412])["event"]
    law = marked(z, p)
    x = common(z)
    z["context"] = (law * conversion(z, "strict", x)).sum((1, 2))
    z["direct"] = prices(z, "strict", x)[0]
    z["risk"] = p[:, :, :10].mean(0)
    z["trader"] = p[:, :, 412:422].mean(0)
    v, j, k = np.indices((10, 5, 5)).reshape(3, -1)
    a = J[v, j]
    b = K[v, k]
    live = z["ten_live"]
    legal = live[:, v] & live[:, a] & live[:, b] & (v != b)
    silent = ~z["32_ten_events"][:, b, 0].any(2)
    clear = z["edge"][:, b, j, 13] > 0
    untouched = legal & silent & ~clear
    mask = (
        legal
        & (v != z["v"][:, None])
        & (a != z["ten_k"][:, None])
        & (a != z["v"][:, None])
        & (v != z["ten_k"][:, None])
    )
    assert not t.reshape(len(t), 250)[~legal].any()
    for name, m, cut in [("sequence", legal, 0.025), ("quiet", untouched, 0.012), ("outside", mask, 0.007)]:
        q = np.where(m, t.reshape(len(t), 250), -1)
        stationary = np.where(m, ref.reshape(len(t), 250), -1).argmax(1)
        best = q.argmax(1)
        high = q.max(1)
        ids = np.flatnonzero(high >= cut)
        order = ids[np.lexsort((ids, -high[ids], z["tick"][ids], z["r"][ids]))]
        assert len(order) > 0
        i = order[np.r_[True, np.diff(z["r"][order]) != 0]]
        pick = best[i]
        triple = (i, v[pick], j[pick], k[pick])
        victim, shooter, helper = v[pick], a[pick], b[pick]
        ok = y[triple] > 0
        open_tick = z["ten_death"][i, victim]
        time = z["frag"][i, helper, shooter % 5]
        pair = (
            (z["frag"][i, shooter, victim % 5] == open_tick)
            & (z["ten_death"][i].argmin(1) == victim)
            & (open_tick <= 128)
        )
        assert (pair[ok] & (time[ok] > open_tick[ok]) & (time[ok] <= 128)).all()
        share = t[i, victim, shooter % 5, :].sum(1)
        yield dict(
            z=z,
            name=name,
            n=len(np.unique(z["r"][m.any(1)])),
            cut=cut,
            i=i,
            v=victim,
            j=shooter,
            k=helper,
            pred=high[i],
            base=ref[triple],
            first=first[triple[:3]],
            mass=share,
            correct=ok,
            pair=pair,
            dt=open_tick,
            back=time,
            traded=y[i, victim, shooter % 5, :].sum(1) > 0,
            changed=pick != stationary[i],
            other=y.reshape(len(t), 250)[i, stationary[i]] > 0,
            delta=shift[i, helper, shooter],
        )


def main():
    rows = []
    for g in lists():
        z, i, gold = g["z"], g["i"], g["correct"]
        opening = g["dt"][gold]
        counter = g["back"][gold]
        other = g["traded"].sum() - gold.sum()
        win = z["win"][i] == (z["side"][i] == g["v"] // 5)
        rows.append(
            dict(
                task=g["name"],
                cut=g["cut"],
                rounds=g["n"],
                calls=len(i),
                coverage=len(i) / g["n"],
                hits=gold.sum(),
                miss=(~gold).sum(),
                pred=g["pred"].mean(),
                stationary=g["base"].mean(),
                rate=gold.mean(),
                old_hits=g["other"].sum(),
                changed=g["changed"].sum(),
                gained=(gold & ~g["other"]).sum(),
                lost=(~gold & g["other"]).sum(),
                opening=g["delta"].mean(),
                pair=g["pair"].sum(),
                any_helper=g["traded"].sum(),
                wrong_helper=other,
                lead=np.median(opening) / 64,
                finish=np.median(counter) / 64,
                gap=np.median(counter - opening) / 64,
                half=(opening >= 32).sum(),
                second=(counter >= 64).sum(),
                won=win[gold].sum(),
                lived=(z["ten_death"][i[gold], g["k"][gold]] > 128).sum(),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "vesuvianitecalls.csv", index=False, float_format="%.10f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
