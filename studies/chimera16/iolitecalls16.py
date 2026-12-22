"""Iolite. First kill calls with extended trade windows by round.

Give 96 ticks after the kill for a trade. Both delayed calls require
the kill to come at least 64 ticks after the read, the stricter one
also excludes any earlier death. Report first fire or damage on either
team as an additional warning diagnostic. Spectator only.
"""

import numpy as np
import pandas as pd
from benitoitecross16 import pulses
from cedarview16 import first
from iolitegrid16 import PREFIX
from iolitewin16 import OUT, data, price, read


def calls():
    z = data()
    q = z["p"] = read(z, "strict", "hazard")
    z["pulse"] = pulses(z)
    z["winprice"] = price(z, "strict", False)
    z["actual"] = z["truth"]
    with np.load(PREFIX) as f:
        for key in ("index", "events", "view", "pos"):
            z["past_" + key] = f[key]
    for task, key, cut in [(5, "late", 0.12), (6, "first", 0.08), (2, "trade", 0.07)]:
        a = q[..., task].reshape(len(q), 50)
        score = a.max(1)
        r = np.flatnonzero(score >= cut)
        ix = r[first(z["r"][r], z["tick"][r], score[r])]
        s, v, i = np.unravel_index(a[ix].argmax(1), (2, 5, 5))
        ok = z["actual"][ix, s, v, i, task] > 0
        yield dict(key=key, z=z, cut=cut, rows=ix, i=(1 - s) * 5 + i, j=s * 5 + v, p=score[ix], ok=ok, task=task)


def main():
    rows = []
    for g in calls():
        z = g["z"]
        a, j, ok = g["rows"], g["j"], g["ok"]
        n = len(np.unique(z["r"]))
        lag = z["dead"][a, z["order"][a, j]][ok]
        first = z["dead"][a].min(1)[ok]
        assert len(lag) > 0 and lag.max() <= 192
        rows.append(
            dict(
                task=g["key"],
                cut=g["cut"],
                rounds=n,
                calls=len(a),
                hits=ok.sum(),
                misses=(~ok).sum(),
                coverage=len(a) / n,
                expected=g["p"].mean(),
                rate=ok.mean(),
                median=np.median(lag) / 64,
                half=(lag >= 32).sum(),
                second=(lag >= 64).sum(),
                earliest=(lag == first).sum(),
                no_death_second=(first >= 64).sum(),
                quiet_second=(z["activity_lag"][a][ok] >= 64).sum(),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "iolitecalls.csv", index=False, float_format="%.9f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
