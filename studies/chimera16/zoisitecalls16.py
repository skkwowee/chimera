"""Zoisite. Forecast all three players in a gun trade.

First threshold crossing per development round, then highest triple
probability. Start half a second after injury. A call requires the exact
first victim, killer and trader within two seconds. Each miss is
classified using observed outcomes only after selection. Locked requires
a loaded original attacker with delay above eight ticks. Compare
current and aged injury-time observations. Replay only.
"""

import numpy as np
import pandas as pd
from andalusiteprice16 import common, prices, subset
from andalusitescore16 import OUT, load, marginal, outcomes, project
from andalusitesound16 import BANK, CACHE
from axinitepair16 import J
from zoisitenet16 import align, path

I = np.arange(10)
K = 5 * (I // 5)[:, None] + np.arange(5)


def lists():
    full = load()
    m = full["age"] == 32
    z = subset(full, m)
    for field in ("edge", "ten_k"):
        z[field] = full[field][m]
    z.update({k: v[m] for k, v in align(full).items()})
    early = align(full, True)
    z["old_gun"] = early["gun"][m]
    z["old_wait"] = early["wait"][m]
    with np.load(path("strict", "ready")) as f:
        for k in ("r", "tick", "v", "age"):
            np.testing.assert_array_equal(f[k][m], z[k])
        t = f["triple"].astype(float)
        first = f["opening"][:, :, :5]
        law = f["q"][m].astype(float)
        z["risk"] = f["first"][m, :10]
        z["safe"] = f["live_return"][m]
        z["shot"] = f["shot"][m]
    with np.load(path("strict", "stale")) as f:
        ref = f["triple"].astype(float)
        z["cmp"] = f["shot"][m]
    y = outcomes(z)
    with np.load(CACHE / "vesuvianiteview-safe-local.npz") as f:
        for key in ("r", "v", "tick", "age"):
            np.testing.assert_array_equal(f[key][m], z[key])
        z["static"] = f["here"][m, ..., 1]
        z["moving"] = f["fresh"][m, ..., 1]
    with np.load(BANK) as f:
        for key in ("r", "v", "tick", "age"):
            np.testing.assert_array_equal(f[key][m], z[key])
        z["fire"] = f["own"][m].any(2)
        z["sounds"] = f["near"][m].any(3)
    shift = z["moving"] - z["static"]
    z["direct"], roll = prices(z, "strict", common(z))
    z["context"] = roll(law)
    z["swing"] = project(z, law)
    z["trader"] = marginal(t)[:, :10]
    v, j, k = np.indices((10, 5, 5)).reshape(3, -1)
    a = J[v, j]
    b = K[v, k]
    live = z["ten_live"]
    legal = live[:, v] & live[:, a] & live[:, b] & (v != b)
    silent = ~z["fire"][:, b]
    clear = z["edge"][:, b, j, 13] > 0
    untouched = legal & silent & ~clear
    old = (np.arange(len(t)), z["ten_k"])
    mask = legal & (z["loaded"][old] & (z["wait"][old] > 8))[:, None]
    assert not t.reshape(len(t), 250)[~legal].any()
    for name, m, cut in [("sequence", legal, 0.025), ("quiet", untouched, 0.012), ("locked", mask, 0.012)]:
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
                aged=g["base"].mean(),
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
    df.to_csv(OUT / "zoisitecalls.csv", index=False, float_format="%.10f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
