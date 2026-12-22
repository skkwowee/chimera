"""Exploratory Salal. Match episodes in the same series at +16.

Victim dead to the shooter by the pause. No prior helper response.
Use the first such episode per round. Exact alive counts and side,
nearest held winner and trade risk, no reuse. Compare trades observed
after the pause with missed trades. Retrospective descriptive gaps only.
"""

import numpy as np
import pandas as pd
from cedarview16 import first
from history16 import OUT, development
from rotateroute16 import bootstrap
from salalbank16 import FILE
from salalscore16 import open_cases, read


def main():
    d = development()[0]
    with np.load(FILE) as f:
        t = dict(f)
    p = read(t, "strict", "full")[:, 15]
    w = read(t, "strict", "winner")[:, 16]
    live = t["alive"][:, :, 2]
    valid = open_cases(t) & t["lost"] & (t["taken"] <= 16)
    r = t["r"]
    ix = np.flatnonzero(valid)
    ix = ix[first(r[ix], t["clock"][ix], -ix)]
    y = t["outcome"] == 3
    print(len(ix), y[ix].sum())
    m = pd.DataFrame(
        dict(
            series=d.series.to_numpy()[r],
            side=t["j"] < 5,
            ours=live[:, :5].sum(1),
            theirs=live[:, 5:].sum(1),
            arena=d["map"].to_numpy()[r],
        )
    )
    out = []
    for arena in (False, True):
        keys = ["series", "side", "ours", "theirs"] + (["arena"] if arena else [])
        pairs = []
        for group in m.loc[ix].groupby(keys).groups.values():
            a = group[y[group]].to_numpy()
            b = group[~y[group]].to_numpy()
            if not len(a) * len(b):
                continue
            dw = abs(w[a, None] - w[b])
            dp = abs(p[a, None] - p[b])
            k, h = np.where((dw <= 0.1) & (dp <= 0.1))
            used = set()
            for j in np.argsort((dw + dp)[k, h], kind="stable"):
                x, z = a[k[j]], b[h[j]]
                if x in used or z in used:
                    continue
                pairs.append((x, z))
                used.update([x, z])
        a, b = np.array(pairs).T
        assert len(np.unique(r[np.r_[a, b]])) == 2 * len(a)
        stat = bootstrap(d, r[a])
        for label, v in dict(
            prior=w,
            risk=p,
            win=t["won"],
            residual=t["won"] - w,
            help=t["first"] <= 128,
            net=(t["dt"][:, 5:] <= 128).sum(1) - (t["dt"][:, :5] <= 128).sum(1),
        ).items():
            out.append(
                dict(
                    map_match=arena,
                    label=label,
                    n=len(a),
                    eligible=len(ix),
                    trades=y[ix].sum(),
                    success=v[a].mean(),
                    miss=v[b].mean(),
                    **stat(v[a].astype(float) - v[b]),
                )
            )
    df = pd.DataFrame(out)
    print(df.to_string(index=False))
    df.to_csv(OUT / "salalmatch.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
