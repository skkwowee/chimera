"""Cassiterite. First spectator forecast per round for each list.

Name the first or second opposing gun kill within five seconds, with
a separate list for each type of response. Development only.
"""

import numpy as np
import pandas as pd
from benitoitecross16 import pulses
from cassiteritebank16 import FILE
from cassiteritenext16 import event, path, target
from cedarview16 import first
from lazulitescore16 import OUT, parts, read, setup


def calls():
    z, b, u, _, _ = setup()
    z["pulse"] = pulses(z)
    p = read(b, "strict", "chain", path)
    flow = event(b)
    y = target(b)[..., 3:]
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["u"], u)
        a = f["active"]
        reach = np.zeros(a.shape, "f")
        reach[a] = f["lines"][:, 0]
    odds = np.stack([*parts(p[..., 0])[:2], *parts(p[..., 1])[:2], parts(p[..., 2])[0]], -1)
    tests = [
        ("opening", 0.45, 0),
        ("second", 0.10, 1),
        ("trade", 0.04, 2),
        ("double", 0.06, 3),
        ("answer", 0.06, 4),
        ("repeat", 0.03, 6),
    ]
    for key, cut, col in tests:
        prob = p[..., col]
        score = prob.max(1)
        cand = np.flatnonzero(score >= cut)
        a = cand[first(z["r"][u[cand]], z["tick"][u[cand]], score[cand])]
        high = prob[a].argmax(1)
        i = high // 5
        other = high % 5 + 5 * (i < 5)
        ok = y[a, high, col] > 0
        assert b["live"][a, i].all() and b["live"][a, other].all()
        lag = flow["lag"] if col else b["lag"]
        yield dict(
            z=z,
            rows=u[a],
            key=key,
            cut=cut,
            p=score[a],
            i=i,
            h=other,
            ok=ok,
            b=b,
            a=a,
            flow=flow,
            reach=reach,
            lead=lag[a],
            odds=odds[a],
            rounds=len(np.unique(z["r"][u])),
        )


def main():
    rows = []
    for g in calls():
        b, a, i, ok = g["b"], g["a"], g["i"], g["ok"]
        lead = g["lead"][ok]
        assert len(lead) and lead.max() <= 320
        own = (i < 5) == b["win_t"][a]
        rows.append(
            dict(
                task=g["key"],
                cut=g["cut"],
                rounds=g["rounds"],
                calls=len(a),
                hits=ok.sum(),
                misses=(~ok).sum(),
                coverage=len(a) / g["rounds"],
                expected=g["p"].mean(),
                rate=ok.mean(),
                median=np.median(lead) / 64,
                second=(lead >= 64).sum(),
                alive=(b["d"][a, i][ok] > 320).sum(),
                advantage=((np.where(i < 5, 1, -1) * b["gap"][a])[ok] > 0).sum(),
                first=np.median(b["lag"][a][ok]) / 64,
                wins=own[ok].sum(),
                action=np.median(b["action"][a][ok]) / 64,
                clean=(b["action"][a][ok] >= 64).sum(),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cassiteritecalls.csv", index=False, float_format="%.9f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
