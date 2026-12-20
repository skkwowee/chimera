"""First direction-free spectator alert per eligible development round.

Sum the two separately fitted first-damage probabilities and cap at one.
This is an uncalibrated score. Simultaneous first damage qualifies here,
although neither side wins a tie in gaprace16. Round ends before three
seconds remain evaluable. Lead measures time to first opposing gun damage,
not first discharge. Coverage uses all eligible rounds. Recall uses rounds
with at least one qualifying outcome after an eligible observation.
Comparisons use each model's first crossing and can differ in time.
No raw commentary examples are saved. The printed example uses the first
held-map forward-only crossing in archive order at 0.60, outcome blind.
"""

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from history16 import OUT, load_forecasts


def main():
    dev = load_forecasts()[0]
    stop = round_limits(dev)
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    rows = []
    for split in ("teams", "maps"):
        with np.load(OUT / f"gaprace-{split}-local.npz") as z:
            r = z["r"]
            raw = {k: z[k].sum(1) for k in ("state", "forward", "reverse")}
        assert len(r) == 8854 and r.max() < len(dev) and np.all(np.diff(r) > 0)
        f = dev.iloc[r].reset_index(drop=True)
        rd = f.groupby(["series", "demo", "round"]).ngroup().to_numpy()
        order = np.argsort(f.seconds.to_numpy(), kind="stable")
        tick = gun[r, :, :, 0]
        assert (tick <= stop[r, None, None]).all()
        byside = np.where((tick > 0) & (tick <= 192), tick, 193).reshape(len(r), 2, -1).min(2)
        first = byside.min(1)
        hit = first <= 192
        tied = hit & (byside[:, 0] == byside[:, 1])
        assert hit.sum() == 1449 and tied.sum() == 6
        total = np.unique(rd).size
        possible = np.unique(rd[hit]).size
        for level in (0.4, 0.5, 0.6, 0.7, 0.8):
            calls = {}
            for model, p in raw.items():
                assert np.isfinite(p).all() and (p >= 0).all()
                high = order[p[order] >= level]
                calls[model] = high[np.unique(rd[high], return_index=True)[1]]
            ctrl = calls["state"]
            for name, a in calls.items():
                assert np.unique(rd[a]).size == len(a)
                good = a[hit[a]]
                lead = first[good] / 64
                score = raw[name].clip(0, 1)
                p = score[a]
                bins = np.minimum(9, (p * 10).astype(int))
                ece = np.abs(np.bincount(bins, weights=p - hit[a], minlength=10)).sum() / len(a)
                _, ia, ib = np.intersect1d(rd[a], rd[ctrl], return_indices=True)
                added = a[~np.isin(rd[a], rd[ctrl])]
                dropped = ctrl[~np.isin(rd[ctrl], rd[a])]
                dt = f.seconds.to_numpy()[a[ia]] - f.seconds.to_numpy()[ctrl[ib]]
                rows.append(
                    dict(
                        split=split,
                        level=level,
                        model=name,
                        eligible=total,
                        possible=possible,
                        calls=len(a),
                        series=f.series.iloc[a].nunique(),
                        coverage=len(a) / total,
                        short_rounds=(stop[r[a]] < 192).sum(),
                        hits=len(good),
                        ties=tied[a].sum(),
                        false_alarms=len(a) - len(good),
                        precision=hit[a].mean(),
                        recall=len(good) / possible,
                        median_lead_s=np.median(lead),
                        lead_half=(lead >= 0.5).sum(),
                        lead_one=(lead >= 1).sum(),
                        lead_two=(lead >= 2).sum(),
                        mean_score=p.mean(),
                        over_one=(raw[name][a] > 1).sum(),
                        bias=p.mean() - hit[a].mean(),
                        ece10=ece,
                        brier=np.mean((p - hit[a]) ** 2),
                        all_window_brier=np.mean((score - hit) ** 2),
                        added=len(added),
                        added_hits=hit[added].sum(),
                        dropped=len(dropped),
                        dropped_hits=hit[dropped].sum(),
                        earlier=(dt < 0).sum(),
                        later=(dt > 0).sum(),
                    )
                )
                if split == "maps" and name == "forward" and level == 0.6:
                    ex = a[raw["state"][a] < level].min()
                    print(
                        "Example cutoff second, forward score, state score, observed delay (193 absent)",
                        f.seconds.iloc[ex],
                        score[ex],
                        raw["state"][ex],
                        first[ex],
                    )
                    print("After a quiet half second, watch for gun damage in the next three seconds.")
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapalert.csv", index=False)
    print(out.query("level==.6 or (split=='maps' and model=='forward')").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
