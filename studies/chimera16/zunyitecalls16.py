"""Zunyite. First spectator forecast per round for each list.

Name a second distinct shooter within 1.5 s of the starter and
five seconds of the pause. Measure lead to the second shooter and
separately to the first action. Exploratory. Development only.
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
from zunyitebank16 import read as follow
from zunyitecheck16 import pooled
from zunyitefit16 import forecasts


def calls():
    z, b, u, _, _ = setup()
    z["pulse"] = pulses(z)
    p = forecasts(b, "fire")
    value = pooled(b, "strict", "cross")
    held = durable(b)
    flow = event(b)
    hit = damage(b)
    x, gear, _ = loadkit(z, b)
    event2 = follow(b)
    y = event2["y"]
    shot = bank(b)
    lull = shot["age"].min(1) >= 16
    rounds = len(np.unique(z["r"][u]))
    tests = [
        ("quiet", 0.12, 2),
        ("next", 0.40, 1),
        ("ally", 0.15, 3),
        ("rival", 0.35, 4),
        ("hit", 0.18, 5),
        ("counter", 0.14, 10),
        ("gain", 0.15, 7),
        ("delay", 0.035, 11),
    ]
    for key, cut, col in tests:
        prob = p[..., col]
        score = prob.max(1)
        cand = np.flatnonzero(score >= cut)
        a = cand[first(z["r"][u[cand]], z["tick"][u[cand]], score[cand])]
        i = prob[a].argmax(1)
        ok = y[a, i, col]
        other = np.full(len(a), -1)
        assert b["live"][a, i].all()
        head = p[a, :, col + 12].argmax(1)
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
            event2=event2,
            lead=event2["lag"][a],
            odds=p[a, :, :12],
            lull=lull[a],
            starter=b["action"][a],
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
                initial=np.median(g["starter"][ok]) / 64,
                lull=g["lull"].sum(),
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
    df.to_csv(OUT / "zunyitecalls.csv", index=False, float_format="%.9f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
