"""Health changes from first sampled multi-sight to cutoff, development only.

One case per observer-window for each definition. Five half-second snapshots
end at cutoff. Freeze the set of visible live opponents at the earliest
qualifying snapshot. Asymmetric requires at least one lacking reverse
potential sight at that instant. Changes include all causes, cannot establish
who hit whom, and exclude damage before the snapshot. Cutoff-only first
sight has zero observation time, so report positive follow-up separately.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    hp = h[:, -5:, :, 5]
    live = hp > 0
    side = np.arange(10) // 5
    with np.load(OUT / "pastview-local.npz") as cache:
        v = cache["possible"][:, -5:] & (side[:, None] != side) & live[..., None] & live[:, :, None, :]
    multi = v.sum(-1) >= 2
    asym = multi & (v & ~v.swapaxes(-1, -2)).any(-1)
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    rows = []
    for definition, mask in [("multi", multi), ("asymmetric", asym)]:
        r, i = np.where(mask.any(1))
        k = mask.argmax(1)[r, i]
        targets = v[r, k, i]
        assert (targets.sum(1) >= 2).all()
        members = targets | (np.arange(10) == i[:, None])
        baseline = hp[r, k]
        assert (baseline[members] > 0).all()
        dead = hp[r, -1] <= 0
        observer = dead[np.arange(len(r)), i]
        deaths = (dead & targets).sum(1)
        changed = (hp[r] != baseline[:, None, :]) & (np.arange(5)[None, :, None] > k[:, None, None])
        changed = changed.any(1)
        self_change = changed[np.arange(len(r)), i]
        any_change = (changed & targets).any(1)
        stable = ~self_change & ~any_change
        assert stable[k == 4].all()
        assert not ((observer | (deaths > 0)) & stable).any()
        for split, base in [("scored", r < n), ("extra", r >= n), ("pooled", r >= 0)]:
            for label, cond in [
                ("all", k >= 0),
                ("prior", k < 4),
                *[(f"lag_{32 * t}_ticks", k == 4 - t) for t in range(5)],
            ]:
                use = base & cond
                if not use.any():
                    continue
                rows.append(
                    dict(
                        definition=definition,
                        split=split,
                        followup=label,
                        cases=use.sum(),
                        windows=np.unique(r[use]).size,
                        rounds=np.unique(rounds[r[use]]).size,
                        observer_dead=observer[use].sum(),
                        any_target_dead=(deaths[use] > 0).sum(),
                        multiple_targets_dead=(deaths[use] >= 2).sum(),
                        both_dead=(observer[use] & (deaths[use] > 0)).sum(),
                        observer_hp_changed=self_change[use].sum(),
                        any_target_hp_changed=any_change[use].sum(),
                        no_hp_change=stable[use].sum(),
                        observer_death_rate=observer[use].mean(),
                        target_death_rate=(deaths[use] > 0).mean(),
                        no_change_rate=stable[use].mean(),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "multifate.csv", index=False, float_format="%.6f")
    print(df[df.followup.isin(["all", "prior"])].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
