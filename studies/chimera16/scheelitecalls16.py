"""Scheelite. First spectator alerts per round, thresholds on development.

Each forecast compares a player with their nearest rival. A named
teammate must deal gun HP to that rival before the player takes any,
with the player surviving untouched by gun for another 1.5 seconds.
All forecasts use spectator data. The facing cut uses projected rays.
"""

import numpy as np
import pandas as pd
from benitoitecross16 import pulses
from cedarview16 import first
from scheelitecheck16 import danger
from scheelitescore16 import OUT, read, setup


def calls():
    z, b, u, _, _ = setup()
    z["pulse"] = pulses(z)
    p = read(u, "strict", "clock")
    ally = b["eligible"]
    facing = danger(z, b, u)["facing"]
    odds = p[..., [0, 1, 3, 4]] * ally[..., None]
    tests = [
        ("facing", 0.25, p[..., 36:41] * facing[..., None]),
        ("late", 0.30, p[..., 41:46]),
        ("risk", 0.6, p[..., 0] * ally * facing),
        ("safe", 0.7, p[..., 36:41]),
    ]
    for key, cut, prob in tests:
        score = prob.reshape(len(u), -1).max(1)
        cand = np.flatnonzero(score >= cut)
        a = cand[first(z["r"][u[cand]], z["tick"][u[cand]], score[cand])]
        high = prob.reshape(len(u), -1)[a].argmax(1)
        if prob.ndim == 3:
            i = high // 5
            h = high % 5
            other = h + 5 * (i // 5)
            ok = b["y"][a, i, 4 if key == "late" else 3] & (b["src"][a, i] == other)
        else:
            i = high
            other = np.full(len(i), -1)
            ok = b["y"][a, i, 0]
        assert ally[a, i].all()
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
            lead=b["lag"][a, i],
            facing=facing[a],
            odds=odds[a],
            rounds=len(np.unique(z["r"][u[ally.any(1)]])),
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
                facing=g["facing"][np.arange(len(i)), i].sum(),
                hit_facing=g["facing"][np.arange(len(i)), i][ok].sum(),
                alive=(b["death"][a, i][ok] > lead + 96).sum(),
                wins=own[ok].sum(),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "scheelitecalls.csv", index=False, float_format="%.9f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
