"""Repeat discharges on fixed development calls, irrespective of prior hits.

Shots are recorded firearm events. All windows lack discharges at ages
0..31 ticks. Null expectations sample uniformly among living slots, and
separately among the actual first shooter's living teammates including
self. Same-side control uses outcome identity only for evaluation.
Older means latest shot 64..127 ticks ago. Recent means 32..63 ticks.
The side null draws either side with equal probability.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    prev = np.load(OUT / "fireclock-local.npz")["age"]
    pose = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    fire = np.load(OUT / "nextfire-local.npy")
    rows = []
    for split in ("teams", "maps"):
        z = np.load(OUT / f"gapname-{split}-local.npz")
        r = z["r"]
        assert r.max() < len(d)
        age = prev[r]
        assert ((age < 0) | (age >= 32)).all()
        live = pose[r, -1, :, 5] > 0
        assert (live.reshape(-1, 2, 5).sum(2) >= 2).all()
        lag = np.where(fire[r] > 0, fire[r], 193)
        first = lag.min(1)
        unique = (first <= 192) & ((lag == first[:, None]).sum(1) == 1)
        actor = lag.argmin(1)
        ix = np.arange(len(r))
        assert live[ix, actor][unique].all()
        side = np.arange(10) // 5 == actor[:, None] // 5
        group = pd.factorize(d.series.iloc[r])[0]
        n = group.max() + 1
        weights = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=3000)
        same = z["target"]
        assert (unique[same] & (first[same] >= 32)).all()
        scopes = dict(unique=unique, timely=unique & (first >= 32), same_pair=same)
        for name, m in scopes.items():
            for bucket, prior in dict(any=age >= 32, recent=(age >= 32) & (age < 64), older=age >= 64).items():
                eligible = prior & live
                repeat = eligible[ix, actor]
                team = (eligible & side).any(1)
                opp = (eligible & ~side).any(1)
                random = eligible.sum(1) / live.sum(1)
                within = (eligible & side).sum(1) / (live & side).sum(1)
                sidechance = ((eligible.any(1)).astype(float) + (team & opp)) / 2
                delta = repeat - within
                for label, mask in dict(both=m, T=m & (actor < 5), CT=m & (actor >= 5)).items():
                    count = weights @ np.bincount(group[mask], minlength=n)
                    gain = weights @ np.bincount(group[mask], weights=delta[mask], minlength=n)
                    lo, hi = np.quantile(gain[count > 0] / count[count > 0], [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            scope=name,
                            prior=bucket,
                            shooter_side=label,
                            calls=len(r),
                            no_shot=(first == 193).sum(),
                            tied=((first <= 192) & ~unique).sum(),
                            n=mask.sum(),
                            prior_any_slot=prior[mask].any(1).sum(),
                            opportunity=eligible[mask].any(1).sum(),
                            same_team=team[mask].sum(),
                            team_random=sidechance[mask].sum() if label == "both" else np.nan,
                            repeat=repeat[mask].sum(),
                            fresh=(~repeat[mask]).sum(),
                            teammate_only=(team & ~repeat & mask).sum(),
                            opponent_only=(~team & opp & mask).sum(),
                            random=random[mask].sum(),
                            within_team_random=within[mask].sum(),
                            excess=delta[mask].mean(),
                            low=lo,
                            high=hi,
                        )
                    )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "gaprepeat.csv", index=False)
    print(table.query("shooter_side=='both' or (prior=='any' and scope=='same_pair')").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
