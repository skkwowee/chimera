"""Lazulite. Spectator review of first qualifying calls per round.

Name the first pair when the killer's team loses fewer players in five seconds.
The friendly team model identifies a shooter without naming an enemy.
All choices use only past features. Outcomes and leads concern the
first opposing gun kill after the pause. Development only.
"""

import numpy as np
import pandas as pd
from benitoitecross16 import pulses
from cedarview16 import first
from lazuliteaudit16 import friendly
from lazulitegate16 import path
from lazulitescore16 import OUT, parts, read, setup


def calls():
    z, b, u, _, _ = setup()
    z["pulse"] = pulses(z)
    p = read(b, "strict", "team")
    ally = friendly(b, "strict", "team")
    shooter, fall, _ = parts(p[..., 3])
    team = ally[..., 20:25].reshape(-1, 10)
    hazard = ally[..., 25:30].reshape(-1, 10)
    odds = np.stack([shooter, fall, team, hazard], -1)
    tests = [
        ("pair", 0.45, p[..., 3]),
        ("late", 0.20, p[..., 4]),
        ("quiet", 0.10, p[..., 5]),
        ("team", 0.08, team),
        ("gate", 0.10, read(b, "strict", "gate", path)[..., 0]),
    ]
    for key, cut, prob in tests:
        score = prob.max(1)
        cand = np.flatnonzero(score >= cut)
        a = cand[first(z["r"][u[cand]], z["tick"][u[cand]], score[cand])]
        high = prob[a].argmax(1)
        if key == "team":
            i = high
            other = np.full(len(i), -1)
            ok = (b["a"][a] == i) & b["y"][a, :, 5].any(1)
        else:
            i = high // 5
            other = high % 5 + 5 * (i < 5)
            ok = b["y"][a, high, dict(pair=3, late=4, quiet=5, gate=5)[key]] > 0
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
                alive=(b["fall"][a][ok] > lead + 96).sum(),
                traded=(b["reply"][a][ok] < 10).sum(),
                wins=own[ok].sum(),
                action=np.median(b["action"][a][ok]) / 64,
                clean=(b["action"][a][ok] >= 64).sum(),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "lazulitecalls.csv", index=False, float_format="%.9f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
