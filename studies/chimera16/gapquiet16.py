"""Held development first alerts split by observed gunfire at ages 0..127.

Audit original first crossing before stratifying. Also show requiring a
silent two seconds before accepting the first call. Later discharges and
damage are separate labels only. All coverage denominators are the full
eligible round set. Silence here is absence of firearm discharge only.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    counts = np.load(OUT / "fireclock-local.npz")["counts"]
    nextfire = np.load(OUT / "nextfire-local.npy", mmap_mode="r")
    damages = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    source = pd.read_csv(OUT / "gapalert.csv").query("model=='forward' and level==.6")
    rows = []
    for split in ("teams", "maps"):
        z = np.load(OUT / f"gaprace-{split}-local.npz")
        r = z["r"]
        assert len(r) == 8854 and r.max() < len(d)
        p = z["forward"].sum(1)
        f = d.iloc[r].reset_index(drop=True)
        rd = f.groupby(["series", "demo", "round"]).ngroup().to_numpy()
        total = np.unique(rd).size
        order = np.argsort(f.seconds.to_numpy(), kind="stable")
        assert not counts[r, -1].any()
        fired = counts[r].any((1, 2))
        high = order[p[order] >= 0.6]

        def first(ix, rd=rd):
            return ix[np.unique(rd[ix], return_index=True)[1]]

        calls = first(high)
        silent = first(high[~fired[high]])
        damage = damages[r, :, :, 0]
        delay = np.where((damage > 0) & (damage <= 192), damage, 193).min((1, 2))
        shot = np.where(nextfire[r] > 0, nextfire[r], 193).min(1)
        hit = delay <= 192
        timely = hit & (delay >= 32)
        ref = source[source.split == split].iloc[0]
        assert (total, len(calls), hit[calls].sum(), timely[calls].sum()) == (
            ref.eligible,
            ref.calls,
            ref.hits,
            ref.lead_half,
        )
        groups = dict(
            first=calls, first_quiet=calls[~fired[calls]], first_prior_fire=calls[fired[calls]], require_quiet=silent
        )
        for label, ix in groups.items():
            good = ix[hit[ix]]
            before_shot = ix[timely[ix] & (shot[ix] >= 32) & (shot[ix] <= delay[ix])]
            rows.append(
                dict(
                    split=split,
                    group=label,
                    eligible=total,
                    calls=len(ix),
                    coverage=len(ix) / total,
                    series=f.series.iloc[ix].nunique(),
                    hits=len(good),
                    misses=len(ix) - len(good),
                    precision=len(good) / len(ix),
                    median_damage_s=np.median(delay[good]) / 64,
                    damage_half=timely[ix].sum(),
                    damage_half_per_call=timely[ix].mean(),
                    damage_half_coverage=timely[ix].sum() / total,
                    discharge=(shot[ix] <= 192).sum(),
                    discharge_half=((shot[ix] >= 32) & (shot[ix] <= 192)).sum(),
                    hits_with_half_before_discharge=len(before_shot),
                    both_half_per_call=len(before_shot) / len(ix),
                    both_half_coverage=len(before_shot) / total,
                    shot_after_damage=(shot[good] > delay[good]).sum(),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "gapquiet.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
