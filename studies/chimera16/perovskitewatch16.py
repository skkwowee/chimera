"""Perovskite. Friendly calls with no hidden lull filter.

Take one initial crossing per round per team on local friendly
observations. Compare the direct head on the exact same pause.
Retain rival initiative, tied first shots and quiet futures as
negatives. Lead to first action in seconds for correct calls.
"""

import numpy as np
import pandas as pd
from cedarview16 import first
from lazulitescore16 import OUT, setup
from perovskitebank16 import read
from perovskitefire16 import truth
from perovskitefit16 import forecasts


def main():
    z, b, u, _, _ = setup()
    p = forecasts(b, "ear")
    y = truth(b).reshape(len(u), 2, 5, -1)
    own = read(b)["age"].reshape(len(u), 2, 5).min(2) >= 16
    r = z["r"][u, None] * 2 + np.arange(2)
    rows = []
    for key, j, task, cut in [
        ("start", 0, 0, 0.35),
        ("quiet", 1, 1, 0.15),
        ("kill", 2, 2, 0.20),
        ("victim", 3, 4, 0.10),
    ]:
        for label, allow in [("all", np.ones_like(own)), ("friendly_lull", own)]:
            score = p[..., j].max(2)
            a, s = np.where(allow & (score >= cut))
            ix = first(r[a, s], z["tick"][u[a]], score[a, s])
            a, s = a[ix], s[ix]
            top = p[a, s, :, j].argmax(1)
            other = p[a, s, :, j + 4].argmax(1)
            ok = y[a, s, top, task]
            actual = s * 5 + top
            assert b["live"][a, actual].all()
            lag = b["action"][a][ok]
            eligible = len(np.unique(r[allow]))
            rows.append(
                dict(
                    task=key,
                    scope=label,
                    cut=cut,
                    eligible=eligible,
                    calls=len(a),
                    hits=ok.sum(),
                    misses=(~ok).sum(),
                    coverage=len(a) / eligible,
                    pred=score[a, s].mean(),
                    rate=ok.mean(),
                    lead=np.median(lag) / 64,
                    second=(lag >= 64).sum(),
                    head=y[a, s, other, task].sum(),
                    won=((s == 0) == b["win_t"][a])[ok].sum(),
                    alive=(b["d"][a, actual][ok] > 320).sum(),
                )
            )
    df = pd.DataFrame(rows)
    assert not df.isna().any().any()
    df.to_csv(OUT / "perovskitewatch.csv", index=False, float_format="%.9f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
