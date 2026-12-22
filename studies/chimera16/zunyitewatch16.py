"""Zunyite. Friendly calls with no hidden lull filter.

Take one initial crossing per round per team on local friendly
observations. Compare the direct head on the exact same pause.
Measure lead in seconds to the second distinct shooter and the
number with a full second before any action. Blank lead indicates zero hits. Development only.
"""

import numpy as np
import pandas as pd
from cedarview16 import first
from lazulitescore16 import OUT, setup
from perovskitebank16 import read
from zunyitebank16 import read as second
from zunyitefit16 import forecasts


def main():
    z, b, u, _, _ = setup()
    p = forecasts(b, "ear")
    link = second(b)
    y = link["y"].reshape(len(u), 2, 5, -1)
    own = read(b)["age"].reshape(len(u), 2, 5).min(2) >= 16
    r = z["r"][u, None] * 2 + np.arange(2)
    rows = []
    for key, j, task, cut in [("next", 1, 1, 0.20), ("quiet", 2, 2, 0.08), ("ally", 3, 3, 0.10), ("rival", 4, 4, 0.18)]:
        for label, allow in [("all", np.ones_like(own)), ("friendly_lull", own)]:
            score = p[..., j].max(2)
            a, s = np.where(allow & (score >= cut))
            ix = first(r[a, s], z["tick"][u[a]], score[a, s])
            a, s = a[ix], s[ix]
            top = p[a, s, :, j].argmax(1)
            other = p[a, s, :, j + 5].argmax(1)
            ok = y[a, s, top, task]
            actual = s * 5 + top
            assert b["live"][a, actual].all()
            lag = link["lag"][a][ok]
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
                    lead=np.median(lag) / 64 if len(lag) else None,
                    clean=(b["action"][a][ok] >= 64).sum(),
                    second=(lag >= 64).sum(),
                    head=y[a, s, other, task].sum(),
                    won=((s == 0) == b["win_t"][a])[ok].sum(),
                    alive=(b["d"][a, actual][ok] > 320).sum(),
                )
            )
    df = pd.DataFrame(rows)
    assert (df.calls > 0).all() and df.lead.isna().equals(df.hits == 0)
    df.to_csv(OUT / "zunyitewatch.csv", index=False, float_format="%.9f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
