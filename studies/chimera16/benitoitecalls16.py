"""Benitoite. First forecast of each category per round. Spectator only.

Name a killer and victim at the pause. Secure requires surviving the
horizon. Traded requires the killer to be returned by an opposing
teammate within 96 ticks and inside the same 192 tick horizon.
Lead is to the named opening death for this sequence. First death
counts only successful forecasts matching the earliest subsequent
casualty at the table, including simultaneous deaths.
"""

import numpy as np
import pandas as pd
from benitoitecross16 import pulses
from benitoitewin16 import OUT, forecasts, path, read, result, saved
from cedarview16 import first


def calls():
    z = saved()
    q = z["p"] = read(z, "strict", "squad", path)
    z["pulse"] = pulses(z)
    z["winprice"] = forecasts(z, "strict")
    z["actual"] = result(z)
    for task, (key, cut) in enumerate([("kill", 0.4), ("secure", 0.25), ("trade", 0.055)]):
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
                quiet_second=(first >= 64).sum(),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "benitoitecalls.csv", index=False, float_format="%.9f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
