"""Brookite. First estimated view, late view, and view plus first hit.

Ties credit any top pick. Same does not require shooting after the
sighting. Quiet lead is the shorter of lead to view and lead to fire
or damage among either candidate.
"""

import numpy as np
import pandas as pd
from anatasescore16 import OUT, data, read
from brookitebank16 import FUTURE, labels
from brookitenet16 import path
from brookitewin16 import forecasts
from cedarview16 import first


def calls():
    z = data()
    a = read(z, "strict", "screen", path)
    z["p"] = a
    z["winprice"] = forecasts(z, "strict")
    with np.load(FUTURE) as f:
        z["lag"], y = labels(f["screen"])
    z["actual"] = y
    v = z["seen"] = a[:, :, 29:44].reshape(len(a), 2, 5, 3)
    for key, cut, prob, truth in [
        ("sight", 0.35, v.sum(3), y.sum(3)),
        ("late", 0.08, v[..., 2], y[..., 2]),
        ("same", 0.15, a[:, :, 49:54], y.sum(3) * z["weights"]),
    ]:
        q = prob.reshape(len(a), 10)
        score = q.max(1)
        r = np.flatnonzero(score >= cut)
        ix = r[first(z["r"][r], z["tick"][r], score[r])]
        i, j = divmod(q[ix].argmax(1), 5)
        ok = truth[ix, i, j] > 0
        yield dict(key=key, z=z, cut=cut, rows=ix, i=i, j=j, p=score[ix], ok=ok)


def main():
    rows = []
    for g in calls():
        z = g["z"]
        a, ok = g["rows"], g["ok"]
        n = len(np.unique(z["r"]))
        lag = z["lag"][a][ok]
        first = np.minimum(z["fire"][a], z["incoming"][a]).min(1)[ok]
        first = np.minimum(first, lag)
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
    df.to_csv(OUT / "brookitecalls.csv", index=False, float_format="%.9f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
