"""Sinhalite. Offline spectator calls, first crossing by round.

Named pick and gun responses on still-open C4 drops plus a wider
helper comparison. Lead is to the first damage dealt, gun return
kill or inventory-confirmed pickup. Multiple task lists can overlap.
"""

import numpy as np
import pandas as pd
from benitoitecross16 import pulses
from cedarview16 import first
from sinhalitepick16 import path
from sinhalitescore16 import OUT, read, setup


def calls():
    z, b, u, _, _ = setup()
    z["pulse"] = pulses(z)
    q = read(u, "strict", "answer")
    p = read(u, "strict", "joint", path)
    pickup = np.pad(p[:, :5], ((0, 0), (0, 5))) * b["opened"][:, None]
    odds = np.stack([pickup, q[..., 6], q[..., 12], q[..., 4]], -1)
    y = b["y"]
    tests = [
        ("pickup", 0.30, 0, b["has"] & (b["pickup"] <= 320)[:, None]),
        ("cover", 0.18, 1, y[..., 6]),
        ("safe", 0.30, 2, y[..., 7]),
        ("hit", 0.55, 3, y[..., 4]),
    ]
    for key, cut, task, truth in tests:
        active = b["opened"] if task == 0 else b["eligible"].any(1)
        score = odds[:, :, task].max(1)
        cand = np.flatnonzero((score >= cut) & active)
        a = cand[first(z["r"][u[cand]], z["tick"][u[cand]], score[cand])]
        i = odds[a, :, task].argmax(1)
        lead = [b["pickup"][a], b["death"][a, b["k"][a]], b["give"][a, i], b["give"][a, i]][task]
        yield dict(
            z=z,
            rows=u[a],
            key=key,
            task=task,
            cut=cut,
            p=score[a],
            i=i,
            ok=truth[a, i],
            b=b,
            a=a,
            lead=lead,
            odds=odds[a],
            pred=p[a],
            rounds=len(np.unique(z["r"][u[active]])),
        )


def main():
    rows = []
    for g in calls():
        b, a, i, ok = g["b"], g["a"], g["i"], g["ok"]
        lead = g["lead"][ok]
        assert len(lead) and lead.max() <= 320
        multiple = b["ally"][a].sum(1) > 1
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
                multiple=multiple.sum(),
                multi_hits=(ok & multiple).sum(),
                plants=b["plant"][a][ok].sum(),
                wins=own[ok].sum(),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "sinhalitecalls.csv", index=False, float_format="%.9f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
