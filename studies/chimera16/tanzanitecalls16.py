"""Tanzanite. Earliest per round spectator calls after the flash.

Require the forecast shooter to open uniquely on the receiving side,
and named victim to be among the earliest gun damage recipients from
this shooter. Tied targets count as a hit for calls. Strict only.
"""

import numpy as np
import pandas as pd
from cedarview16 import first
from tanzaniteedge16 import OUT, path, read, sample
from tanzanitewin16 import forecasts


def calls():
    z = sample()
    a = read(z, "strict", "sweep", path)
    z["p"] = a
    z["winprice"] = forecasts(z, "strict")
    for key, cut, field in [("pair", 0.2, 7), ("clean", 0.1, 17)]:
        q = a[:, 0, :, field : field + 5].reshape(len(a), 25)
        score = q.max(1)
        r = np.flatnonzero(score >= cut)
        ix = r[first(z["r"][r], z["tick"][r], score[r])]
        i, j = divmod(q[ix].argmax(1), 5)
        ok = z["weights"][ix, 0, i, j] > 0
        if key == "clean":
            ok &= z["label"][ix, 0, i, 3]
        yield dict(key=key, z=z, cut=cut, rows=ix, i=i, j=j, p=score[ix], ok=ok)


def main():
    rows = []
    for g in calls():
        z = g["z"]
        a, i, ok = g["rows"], g["i"], g["ok"]
        n = len(np.unique(z["r"]))
        lag = z["dealt"][a, 0, i][ok] - 32
        first = z["fire"][a].min((1, 2))[ok] - 32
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
                quiet_half=(first >= 32).sum(),
                quiet_second=(first >= 64).sum(),
                wins=z["win"][a][ok].sum(),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tanzanitecalls.csv", index=False, float_format="%.9f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
