"""Andradite. One call per task and round on development replays.
A fatal first further opposing gun injury within two seconds, a late one,
or a fatal first injury with a surviving ally trade. Baselines pick the
pair at the same instant using the hit path or simple trade fraction.
"""

import numpy as np
import pandas as pd
from allanitescore16 import v
from andraditenet16 import K, V, old, path
from andraditepair16 import OUT, data, labels, panel
from monaziteear16 import EARLY
from monazitenet16 import read as weapons
from prehnitescore16 import price, read


def calls():
    z = data()
    t = z["t"]
    p = panel(z, "strict", "joint")
    dt, _, fatal, y = labels(t)
    z["p"] = read(z, "strict", "curve", path)
    z["open"] = p
    z["item"] = weapons(t)[1][:, 1]
    table = price(z, "strict")[0]
    z["price"] = (z["p"]["count"] * table).sum(1)
    z["original"] = (read(z, "strict", "race", old)["count"] * table).sum(1)
    with np.load(EARLY) as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        z["shot"], z["hurt"], z["dealt"], _ = f["event"][:, 0].transpose(2, 0, 1)
    z["hit"] = dt
    allow = t["live"][:, K] & t["live"][:, V]
    for key, cut, a, b, label in [
        ("opening", 0.35, p["kill"].sum(2), p["hit"].sum(2), fatal),
        ("late", 0.08, p["kill"][:, :, 1], p["hit"][:, :, 1], y[:, :, 1]),
        ("trade", 0.05, np.minimum(p["trade"], p["kill"].sum(2)), p["simple"], z["labels"]["returned"] & fatal),
    ]:
        forecast = np.where(allow, a, -1)
        base = np.where(allow, b, -1)
        score = forecast.max(1)
        rows = np.flatnonzero(score >= cut)
        ix = rows[v.first(z["r"][rows], t["clock"][rows], score[rows])]
        edge = forecast[ix].argmax(1)
        prior = base[ix].argmax(1)
        i, j = K[edge], V[edge]
        ok = label[ix, edge].astype(bool)
        tick = z["hit"][ix, edge]
        before = np.minimum(z["shot"][ix, i], z["shot"][ix, j])
        assert (tick[ok] <= 128).all() and (tick[ok] > 0).all()
        yield dict(
            key=key,
            z=z,
            cut=cut,
            rows=ix,
            edge=edge,
            i=i,
            j=j,
            rounds=np.unique(z["r"][allow.any(1)]).size,
            p=score[ix],
            previous=base[ix, edge],
            ok=ok,
            prior=label[ix, prior].astype(bool),
            tick=tick,
            before=before,
            trade=z["labels"]["returned"][ix, edge],
            won=(z["y"][ix] > 0) == (j < 5),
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
                old=g["prior"].sum(),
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
    df.to_csv(OUT / "andraditecalls.csv", index=False, float_format="%.9f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
