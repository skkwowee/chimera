"""Apatite. Spectator review of first qualifying calls per round.

Name a kill pair, a delayed untraded kill, or a subsequent gun trade.
The friendly team model identifies a shooter without naming an enemy.
All choices use only past features. Outcomes and leads concern the
first opposing gun kill after the pause. Development only.
"""

import numpy as np
import pandas as pd
from apatiteaudit16 import friendly
from apatitescore16 import OUT, parts, read, setup
from benitoitecross16 import pulses
from cedarview16 import first


def calls():
    z, b, u, _, _ = setup()
    z["pulse"] = pulses(z)
    p = read(b, "strict", "cross")
    ally = friendly(b, "strict", "team")
    shooter, fall, _ = parts(p[..., 0])
    team = ally[..., :5].reshape(-1, 10)
    hazard = ally[..., 5:10].reshape(-1, 10)
    odds = np.stack([shooter, fall, team, hazard], -1)
    tests = [("pair", 0.50, p[..., 0]), ("late", 0.17, p[..., 4]), ("trade", 0.08, p[..., 2]), ("team", 0.30, team)]
    for key, cut, prob in tests:
        score = prob.max(1)
        cand = np.flatnonzero(score >= cut)
        a = cand[first(z["r"][u[cand]], z["tick"][u[cand]], score[cand])]
        high = prob[a].argmax(1)
        if key == "team":
            i = high
            other = np.full(len(i), -1)
            ok = b["a"][a] == i
        else:
            i = high // 5
            other = high % 5 + 5 * (i < 5)
            ok = b["y"][a, high, dict(pair=0, late=4, trade=2)[key]] > 0
        assert b["live"][a, i].all()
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
            lead=b["lag"][a],
            odds=odds[a],
            rounds=len(np.unique(z["r"][u])),
        )


def main():
    rows = []
    for g in calls():
        b, a, i, ok = g["b"], g["a"], g["i"], g["ok"]
        lead = g["lead"][ok]
        assert len(lead) and lead.max() <= 192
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
                alive=(b["fall"][a][ok] > lead + 96).sum(),
                traded=(b["reply"][a][ok] < 10).sum(),
                wins=own[ok].sum(),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "apatitecalls.csv", index=False, float_format="%.9f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
