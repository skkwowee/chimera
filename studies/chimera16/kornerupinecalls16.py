"""Kornerupine. When does a preplant forecast identify a player?

Set review thresholds on development. Pick highest probability player
at first crossing per round and task. Every event requires a plant.
Time to plant among hits is a lower bound for postplant actions.
Each denominator includes all eligible rounds, even without a plant.
"""

import numpy as np
import pandas as pd
from benitoitecross16 import pulses
from cedarview16 import first
from kornerupinescore16 import OUT, TASK, read, setup


def calls():
    z, b, u, _, _ = setup()
    plan = read(u, "strict", "role")
    action = plan[:, 7:77].reshape(-1, 10, 7)
    z["pulse"] = pulses(z)
    for key, cut in [("support", 0.65), ("contest", 0.2), ("fight", 0.15), ("clean", 0.08), ("trade", 0.015)]:
        task = TASK.index(key)
        q = action[:, :, task]
        score = q.max(1)
        which = q.argmax(1)
        eligible = np.flatnonzero(score >= cut)
        a = eligible[first(z["r"][u[eligible]], z["tick"][u[eligible]], score[eligible])]
        i = which[a]
        ix = u[a]
        assert b["at_read"][a, i].all()
        yield dict(
            z=z,
            rows=ix,
            key=key,
            task=task,
            cut=cut,
            p=score[a],
            ok=b["roles"][a, i, task],
            i=i,
            plan=plan[a],
            label=b["plant_site"][a],
            lag=b["lag"][a],
            lead=b["lag"][a],
            odds=action[a],
            roles=b["roles"][a],
            distance=b["distance"][a],
            win=b["win_t"][a],
            rounds=len(np.unique(z["r"][u])),
        )


def main():
    rows = []
    for g in calls():
        z = g["z"]
        a, ok = g["rows"], g["ok"]
        lead = g["lead"][ok]
        no_loss = z["dead_ext"][a].min(1)[ok] >= 64
        assert np.isfinite(lead).all()
        wrong = g["roles"][:, :, g["task"]].any(1) & ~ok
        no_plant = g["label"] == 2
        own = (g["i"] < 5) == g["win"]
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
                median=np.median(lead) / 64 if len(lead) else np.nan,
                second=(lead >= 64).sum(),
                clear=((lead >= 64) & no_loss).sum(),
                other=wrong.sum(),
                absent=no_plant.sum(),
                wins=own[ok].sum(),
                misswin=own[~ok].sum(),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "kornerupinecalls.csv", index=False, float_format="%.9f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
