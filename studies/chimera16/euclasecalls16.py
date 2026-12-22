"""Euclase. At the first qualifying injury per round predict damage or a trade.

Lock selects attacks on a loaded gun with over 33 ticks of delay.
Late requires first damage on that edge in ticks 49 to 128. A trade
requires an opposing gun kill and a subsequent surviving teammate
return through tick 128. Measure lead to the first death for trades.
Compare previous picks at the same calls. Development spectator only.
"""

import numpy as np
import pandas as pd
from allanitescore16 import OUT, read, v
from bastnasitebay16 import path as bay
from euclasescore16 import K, V, data, path, weapons
from monaziteear16 import EARLY, REV, START


def calls():
    z = data()
    t = z["t"]
    p = read(z, "strict", "ready", path)
    old = read(z, "strict", "timer", path)
    z["p"] = p
    z["item"] = weapons(t)[1][:, 1]
    with np.load(bay("strict")) as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        z["price"] = (p["count"] * f["cost"]).sum(1)
        z["original"] = (old["count"] * f["cost"]).sum(1)
    with np.load(EARLY) as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        z["shot"], z["hurt"], z["dealt"], _ = f["event"][:, 0].transpose(2, 0, 1)
    with np.load(START) as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        z["hit"] = f["duel"][:, REV]
    live = t["live"][:, K] & t["live"][:, V]
    lock = z["wait"][:, V] > 33
    for key, cut, allow, field, col in [
        ("lock", 0.35, live & lock, "hit", 0),
        ("opening", 0.60, live, "hit", 0),
        ("late", 0.15, live, "hit", 1),
        ("trade", 0.10, live, "reply", None),
    ]:

        def mask(q, field=field, col=col, allow=allow):
            a = q[field]
            return np.where(allow, a.sum(2) if col is None else a[:, :, col], -1)

        forecast = mask(p)
        base = mask(old)
        score = forecast.max(1)
        rows = np.flatnonzero(score >= cut)
        ix = rows[v.first(z["r"][rows], t["clock"][rows], score[rows])]
        edge = forecast[ix].argmax(1)
        prior = base[ix].argmax(1)
        i, j = K[edge], V[edge]
        label = z["labels"]["returned"] if field == "reply" else z["hit_y"][:, :, col]
        ok = label[ix, edge].astype(bool)
        tick = t["dt"][ix, j] if field == "reply" else z["hit"][ix, edge]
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
    df.to_csv(OUT / "euclasecalls.csv", index=False, float_format="%.9f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
