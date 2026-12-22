"""Petalite. First spectator alerts per round, thresholds on development.

Forecast an unanswered first hit at +1..5s or name a victim and
responder before contact. A successful reply need not save the victim.
All leads below refer to incoming damage, separate time to reply.
"""

import numpy as np
import pandas as pd
from benitoitecross16 import pulses
from cedarview16 import first
from petaliteear16 import path as sound
from petalitescore16 import OUT, read, setup
from petalitetriad16 import path


def calls():
    z, b, u, _, _ = setup()
    z["pulse"] = pulses(z)
    p = read(u, "strict", "race")
    q = read(u, "strict", "link", path)
    e = read(u, "strict", "ears", sound)
    ally = b["eligible"]
    odds = np.stack([p[..., 4], e[..., 4], p[..., 0], q[..., :5].sum(2)], -1) * ally[..., None]
    tests = [
        ("late", 0.40, odds[:, :, 0]),
        ("ear", 0.38, odds[:, :, 1]),
        ("help", 0.15, q[:, :, :5]),
        ("quick", 0.09, q[:, :, 20:25]),
    ]
    for key, cut, prob in tests:
        score = prob.reshape(len(u), -1).max(1)
        cand = np.flatnonzero(score >= cut)
        a = cand[first(z["r"][u[cand]], z["tick"][u[cand]], score[cand])]
        high = prob.reshape(len(u), -1)[a].argmax(1)
        if prob.ndim == 3:
            i = high // 5
            h = high % 5
            ok = b["helper"][a, i, h]
            if key == "quick":
                ok = ok & (b["delay"][a, i] <= 32)
            other = h + 5 * (i // 5)
        else:
            i = high
            other = np.full(len(i), -1)
            ok = b["y"][a, i, 4]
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
            gap=b["delay"][a, i],
            odds=odds[a],
            rounds=len(np.unique(z["r"][u[ally.any(1)]])),
        )


def main():
    rows = []
    for g in calls():
        b, a, i, ok = g["b"], g["a"], g["i"], g["ok"]
        lead = g["lead"][ok]
        gap = g["gap"][ok]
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
                reply=np.median(lead + gap) / 64 if gap.max() <= 96 else np.nan,
                alive=(b["death"][a, i][ok] > lead + 96).sum(),
                wins=own[ok].sum(),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "petalitecalls.csv", index=False, float_format="%.9f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
