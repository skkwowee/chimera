"""Forecast the sole casualty of a first firearm exchange.

Either shooter or target can be the only one of the pair lost by
two seconds after first damage. Keep both alive, both dead and no
firearm hit as a common abstention outcome. Score the distribution on
all clocks, then compare names at identical times. Compare both a
generic conditional risk and the simpler ranking by chance of receiving
the first hit. A tied first tick shares credit over all directed links.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from costgrid16 import read
from costjoint16 import targets
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts
from leanwarn16 import first


def player(q):
    p = q[:, :, 1] @ np.eye(10)[J] + q[:, :, 2] @ np.eye(10)[I]
    return np.c_[p, 1 - p.sum(1)]


def bank(t):
    r = t["r"]
    with np.load(OUT / "edgejoint-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        hit = f["full"][:, :50]
    out = {}
    with np.load(OUT / "costfate-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        for k in ("full", "team", "gear", "state", "wrong", "peer"):
            out[k] = player(f[k] * hit[:, :, None])
    for p in out.values():
        assert p.min() > -1e-6
        np.testing.assert_allclose(p.sum(1), 1)
    return out, hit


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    t = read()
    r = t["r"]
    y = player(targets(t))
    pred, hit = bank(t)
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    sec = d.seconds.to_numpy()[r]
    row = np.arange(len(r))
    pick = pred["full"][:, :10].argmax(1)
    confidence = pred["full"][row, pick]
    damage = hit @ np.eye(10)[J]
    harm = damage.argmax(1)
    p = y[row, pick]
    heads = {k: v[:, :10].argmax(1) for k, v in pred.items()}
    heads["damage"] = harm
    rows = []
    for scope, m in dict(
        all=r >= 0, core=r < n, extra=r >= n, disagree=pick != harm, unique_or_none=~t["hit"] | t["unique"]
    ).items():
        f = d.iloc[r[m]]
        w = np.ones(len(f)) / len(f)
        for k, h in heads.items():
            if k == "full":
                continue
            if k != "damage":
                cost = ((pred["full"][m] - y[m]) ** 2).sum(1)
                diff = ((pred[k][m] - y[m]) ** 2).sum(1) - cost
                rows.append(
                    dict(
                        scope=scope,
                        task="brier",
                        ref=k,
                        n=m.sum(),
                        value=cost.mean(),
                        base=cost.mean() + diff.mean(),
                        **compare(f, diff, w),
                        gain=diff.mean(),
                    )
                )
            diff = p[m] - y[row, h][m]
            rows.append(
                dict(
                    scope=scope,
                    task="top",
                    ref=k,
                    n=m.sum(),
                    value=p[m].mean(),
                    base=y[row, h][m].mean(),
                    gain=diff.mean(),
                    **compare(f, diff, w),
                )
            )
    for cut in [0.1, 0.2, 0.3, 0.4]:
        for mode, policy in [("full", confidence), ("state", pred["state"][:, :10].max(1))]:
            ids = first(policy >= cut, rd, sec)
            if not len(ids):
                continue
            f = d.iloc[r[ids]]
            w = np.ones(len(f)) / len(f)
            same = y[ids, pick[ids]]
            for ref in ["damage", "state", "team"]:
                q = y[ids, heads[ref][ids]]
                diff = same - q
                rows.append(
                    dict(
                        scope=mode,
                        task="calls",
                        cut=cut,
                        ref=ref,
                        n=len(ids),
                        rounds=len(np.unique(rd)),
                        hits=same.sum(),
                        misses=len(ids) - same.sum(),
                        mean=confidence[ids].mean(),
                        value=same.mean(),
                        base=q.mean(),
                        gain=diff.mean(),
                        lead1=same[t["time"][ids] >= 64].sum(),
                        ref_hits=q.sum(),
                        **compare(f, diff, w),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "costnamed.csv", index=False)
    print(df.query("scope=='all' and task=='top'").iloc[:, :8].to_string(index=False))


if __name__ == "__main__":
    main()
