"""Sugilite. First preplant spectator calls by round and question.

Focus always means the site with the higher combined T access score.
Plant timing uses the observed completion. Movement lead is to the
scoring snapshot, not to onset of motion or entry. Count calls with no
death for a second separately. First crossing ties go to higher odds.
"""

import numpy as np
import pandas as pd
from benitoitecross16 import pulses
from cedarview16 import first
from sugilitecheck16 import movement
from sugiliteplan16 import OUT, add, data, locations, read


def calls():
    z = add(data())
    u, lag, label, _ = locations(z)
    plan = read(u, "strict", "choice")
    action = movement(z, "strict", "pool").reshape(-1, 10, 16)
    z["pulse"] = pulses(z)
    z["move"] = action
    for key, cut, task in [("other", 0.25, None), ("join", 0.50, 2), ("push", 0.8, 4), ("contest", 0.20, 7)]:
        q = plan[:, 1:2] if task is None else action[u, :, task]
        score = q.max(1)
        which = q.argmax(1)
        eligible = np.flatnonzero(score >= cut)
        a = eligible[first(z["r"][u[eligible]], z["tick"][u[eligible]], score[eligible])]
        i = which[a]
        ix = u[a]
        valid = label[a] == 1 if task is None else z["actions"][ix, i, task]
        lead = lag[a] if task is None else z["duration"][ix]
        yield dict(
            z=z,
            rows=ix,
            key=key,
            task=task,
            cut=cut,
            p=score[a],
            ok=valid,
            i=i,
            plan=plan[a],
            label=label[a],
            lag=lag[a],
            lead=lead,
            rounds=len(np.unique(z["r"][u])),
        )


def main():
    rows = []
    for g in calls():
        z = g["z"]
        a, ok = g["rows"], g["ok"]
        lead = g["lead"][ok]
        no_loss = z["dead_ext"][a].min(1)[ok] >= 64
        assert np.isfinite(lead).all() and len(lead) > 0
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
                clear=((lead >= 64) & no_loss).sum(),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "sugilitecalls.csv", index=False, float_format="%.9f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
