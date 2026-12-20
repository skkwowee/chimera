"""Victim-window descriptions of the first recorded injury in the age band.
Prior means ticks -32..-1, hit means firearm HP damage to that shooter,
fire means any weapon_fire. Fresh excludes impact-tick fire or return hits.
Lead is the earliest other teammate return hit after impact. No requirement
to survive until cutoff. Victim-side wins repeat across injuries in a round.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    data = np.load(OUT / "retaliate-local.npz")
    event = data["event"]
    r, j = np.where((event[..., 0] > 0) & (event[..., 5] == 0))
    age, i, _, left, _, _ = event[r, j].T
    assert ((age >= 33) & (age <= 96) & (i // 5 != j // 5)).all()
    helper = (np.arange(10) // 5 == j[:, None] // 5) & (np.arange(10) != j[:, None])
    a = data["answer"][r, j]
    prior_hit = (a[:, :, 4] > 0) & helper
    prior_fire = (a[:, :, 3] > 0) & helper
    simultaneous = a[:, :, 6:].any(2) & helper
    reply = (a[:, :, 1] > 0) & helper
    first = np.where(reply, a[:, :, 1], 33).min(1)
    helped = first <= 32
    lethal = left == 0
    win = d.win.to_numpy()[r] == (j < 5)
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    stages = dict(
        all=r >= 0,
        prior_hit=prior_hit.any(1),
        prior_fire_only=prior_fire.any(1) & ~prior_hit.any(1),
        same_tick_only=~(prior_hit | prior_fire).any(1) & simultaneous.any(1),
        fresh=~(prior_hit | prior_fire | simultaneous).any(1),
    )
    assert np.stack(list(stages.values())[1:]).sum(0).min() == 1
    rows = []
    for split, g in dict(scored=r < n, extra=r >= n).items():
        for status, s in dict(all=g, lethal=lethal, nonlethal=~lethal).items():
            for stage, m in stages.items():
                b = g & s & m
                if not b.any():
                    continue
                h = b & helped
                late = h & (first > 6)
                very_late = h & (first > 16)
                multi = b & (reply.sum(1) > 1)
                row = dict(
                    split=split,
                    status=status,
                    prior=stage,
                    injuries=b.sum(),
                    rounds=len(np.unique(rd[b])),
                    helped=h.sum(),
                    rate=h.sum() / b.sum(),
                    after6=late.sum(),
                    after16=very_late.sum(),
                    multiple=multi.sum(),
                    same_helper_prior_hit=(b & (reply & prior_hit).any(1)).sum(),
                    fresh_helper=(b & (reply & ~(prior_hit | prior_fire | simultaneous)).any(1)).sum(),
                )
                for key, z in dict(
                    reply=h, no_reply=b & ~helped, after6=late, after16=very_late, multiple=multi
                ).items():
                    row[key + "_wins"] = win[z].sum()
                    row[key + "_win_rate"] = win[z].mean() if z.any() else np.nan
                rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "impactaudit.csv", index=False)
    print(out.query("status=='all' or prior=='all'").iloc[:, :16].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
