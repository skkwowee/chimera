"""Chrysoberyl. First spectator forecast per round for each list.

Name the first or second opposing gun kill within five seconds, with
a separate list for each type of response. Development only.
"""

import numpy as np
import pandas as pd
from benitoitecross16 import pulses
from cassiteritebank16 import FILE
from cedarview16 import first
from chrysoberylcheck16 import pooled
from chrysoberylcompare16 import truth
from chrysoberylpool16 import durable
from chrysoberyltrack16 import event, path
from lazulitescore16 import OUT, parts, read, setup


def calls():
    z, b, u, _, _ = setup()
    z["pulse"] = pulses(z)
    p = read(b, "strict", "track", path)
    value = pooled(b, "strict", "link")
    held = durable(b)
    flow = event(b)
    y = truth(b)
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["u"], u)
        a = f["active"]
        reach = np.zeros(a.shape, "f")
        reach[a] = f["lines"][:, 0]
    odds = np.stack([*parts(p[..., 0])[:2], *parts(p[..., 1])[:2], *parts(p[..., 2])[:2], parts(p[..., 3])[0]], -1)
    tests = [
        ("second", 0.10, 1),
        ("quiet", 0.02, 2),
        ("trade", 0.04, 3),
        ("delayed", 0.08, 4),
        ("answer", 0.06, 7),
        ("respond", 0.01, 8),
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
        lag = b["lag"] if col == 4 else flow["lag"]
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
            value=value,
            held=held,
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
                too_early=((b["action"][a] < 64) & ~ok).sum(),
                durable=g["held"][a[ok], i[ok] // 5].sum(),
                no_second=(g["flow"]["who"][a] >= 10).sum(),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "chrysoberylcalls.csv", index=False, float_format="%.9f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
