"""Does the second forecast horizon help away from imminent resolution?

Use held strict forecasts only. Compare adding the latest win log-odds
increment to the five-second forecast against an increment from the
same round five seconds ago. Current baseline preserved throughout.
Require identical living players and C4 holder in the stable subset.
Account for repeated pauses and round mix. Conditioning on the current
state cannot establish why a player's decision helped.
"""

import numpy as np
import pandas as pd
from commitjoint16 import data
from history16 import OUT, development
from leanclock16 import weights
from passagegrid16 import read
from pressmatch16 import compare
from replymix16 import load
from scipy.special import expit, logit


def main():
    d = development()[0]
    t = read()
    r = t["r"]
    g, _ = data()
    np.testing.assert_array_equal(r, g["r"])
    a = load("passagevalue", "strict", r)
    frame = d.iloc[r]
    rd = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    sec = frame.seconds.to_numpy()
    n = len(r)
    ix = pd.MultiIndex.from_arrays([rd, sec])
    prior = ix.get_indexer(pd.MultiIndex.from_arrays([rd, sec - 5]))
    has = prior >= 0
    same = has.copy()
    for k in ["live", "carrier"]:
        same &= (g[k][prior] == g[k]).all(1)
    ref = a["early"]
    now = a["full"]
    change = logit(now) - logit(ref)
    lag = expit(logit(ref) + change[prior.clip(min=0)])
    left = t["left"]
    balance = (ref >= 0.25) & (ref <= 0.75)
    both = g["live"].reshape(n, 2, 5).sum(2).min(1) >= 3
    rows = []
    for tag, ok in dict(
        all=r >= 0,
        deadline=left <= 15,
        open=left > 15,
        far=left > 45,
        both=both,
        close=balance,
        contested=both & balance & (left > 15),
        prior=has,
        stable=same,
        stable_contested=same & both & balance & (left > 15),
    ).items():
        pairs = {"early": ref}
        if has[ok].all():
            pairs["lag"] = lag
        part = frame.iloc[ok]
        w = weights(part)
        for label, p in pairs.items():
            shift = now[ok] - p[ok]
            out = compare(part, t["win"][ok], p[ok], now[ok], w)
            rows.append(
                dict(
                    scope=tag,
                    ref=label,
                    rounds=len(np.unique(rd[ok])),
                    mean_abs=w @ np.abs(shift),
                    bias=w @ (now[ok] - t["win"][ok]),
                    **out,
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "passageaudit.csv", index=False)
    print(
        df[["scope", "ref", "n", "base", "brier", "gain", "series_low", "series_high", "event_low", "event_high"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
