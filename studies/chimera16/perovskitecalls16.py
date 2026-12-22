"""Perovskite. First spectator forecast per round for each list.

After 16 ticks without shots, name the first unique starter and
score the outcome. Lead is to first shot. Development only.
"""

import numpy as np
import pandas as pd
from benitoitecross16 import pulses
from cassiteritenext16 import event
from cedarview16 import first
from chrysoberylpool16 import durable
from diasporehit16 import flow as damage
from diasporepool16 import loadkit
from lazulitescore16 import OUT, setup
from perovskitebank16 import read as bank
from perovskitecheck16 import pooled
from perovskitefire16 import truth
from perovskitefit16 import forecasts


def calls():
    z, b, u, _, _ = setup()
    z["pulse"] = pulses(z)
    p = forecasts(b, "fire")
    value = pooled(b, "strict", "starter")
    held = durable(b)
    flow = event(b)
    hit = damage(b)
    x, gear, _ = loadkit(z, b)
    y = truth(b)
    shot = bank(b)
    lull = shot["age"].min(1) >= 16
    rounds = len(np.unique(z["r"][u[lull]]))
    tests = [
        ("quiet", 0.20, 1),
        ("start", 0.40, 0),
        ("late", 0.10, 3),
        ("kill", 0.25, 2),
        ("fall", 0.10, 4),
        ("gain", 0.20, 7),
        ("trade", 0.025, 6),
    ]
    for key, cut, col in tests:
        prob = p[..., col]
        score = prob.max(1)
        cand = np.flatnonzero(lull & (score >= cut))
        a = cand[first(z["r"][u[cand]], z["tick"][u[cand]], score[cand])]
        i = prob[a].argmax(1)
        ok = y[a, i, col]
        other = np.full(len(a), -1)
        assert b["live"][a, i].all()
        head = p[a, :, col + 9].argmax(1)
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
            hit=hit,
            gear=gear,
            active=x,
            value=value,
            held=held,
            flow=flow,
            shot=shot,
            lead=b["action"][a],
            odds=p[a, :, :9],
            rounds=rounds,
            head=y[a, head, col],
            same=i == head,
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
                first_kill=(b["a"][a][ok] == i[ok]).sum(),
                wins=own[ok].sum(),
                first_victim=(b["v"][a][ok] == i[ok]).sum(),
                clean=(b["action"][a][ok] >= 64).sum(),
                too_early=((b["action"][a] < 64) & ~ok).sum(),
                durable=g["held"][a[ok], i[ok] // 5].sum(),
                head=g["head"].sum(),
                same=g["same"].sum(),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "perovskitecalls.csv", index=False, float_format="%.9f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
