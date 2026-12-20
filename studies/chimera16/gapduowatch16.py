"""Fixed spectator calls. Top two shooter marginals vs best unordered pair.
Same-side picks score zero on all calls, also compare the opposing subset.
Either damage and reciprocal firearm damage count within 3 seconds even
when other players hit earlier. Lead to pair damage is conditional on hit.
Timely requires no earlier global shot in ticks +1..31. Keep all negatives.
Conditional scores rank candidates only. Bootstrap resamples series.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    rows = []
    for split in ["teams", "maps"]:
        z = np.load(OUT / f"gaplatent-{split}-local.npz")
        r = z["r"]
        np.testing.assert_array_equal(r, np.load(OUT / f"gapname-{split}-local.npz")["r"])
        a = np.arange(len(r))
        gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]
        damage = np.where((gun > 0) & (gun <= 192), gun, 193)
        earliest = damage.min((1, 2))
        f = np.load(OUT / "nextfire-local.npy")[r]
        shot = np.where(f > 0, f, 193).min(1)
        series = d.series.to_numpy()[r]
        for model in ["pair", "shooter", "mixed", "later"]:
            p = z[model]
            marg = p.sum(2)
            top = np.argsort(-marg, axis=1, kind="stable")[:, :2]
            opposed = top[:, 0] // 5 != top[:, 1] // 5
            pair = p[:, :5, 5:] + p[:, 5:, :5].transpose(0, 2, 1)
            i, j = divmod(pair.reshape(len(r), 25).argmax(1), 5)
            j += 5
            agree = (top.min(1) == i) & (top.max(1) == j)
            ref = np.minimum(damage[a, i, j], damage[a, j, i]) <= 192
            for key, u, v in [
                ("top_two", *top.T),
                ("pair", i, j),
                ("each_side", marg[:, :5].argmax(1), 5 + marg[:, 5:].argmax(1)),
            ]:
                x, y = damage[a, u, v], damage[a, v, u]
                t = np.minimum(x, y)
                hit = t <= 192
                both = np.maximum(x, y) <= 192
                assert (shot[hit] <= t[hit]).all()
                for scope, m in dict(
                    all=a >= 0,
                    opposed=opposed,
                    same_side=~opposed,
                    disagree=opposed & ~agree,
                    **{f"pair_score_{cut}": pair.max((1, 2)) >= cut for cut in (0.3, 0.5, 0.7)},
                ).items():
                    if not m.any():
                        continue
                    good = hit & m
                    delta = hit[m].astype(int) - ref[m]
                    by = pd.Series(delta).groupby(series[m]).agg(["sum", "size"]).to_numpy()
                    draw = by[np.random.default_rng(16).integers(len(by), size=(5000, len(by)))].sum(1)
                    low, high = np.quantile(draw[:, 0] / draw[:, 1], [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            model=model,
                            rule=key,
                            scope=scope,
                            calls=m.sum(),
                            opposing_top=opposed[m].sum(),
                            agree=agree[m].sum(),
                            any_damage=good.sum(),
                            reciprocal=both[m].sum(),
                            first_damage=(good & (t == earliest)).sum(),
                            timely=(good & (shot >= 32)).sum(),
                            one_sec=(good & (shot >= 64)).sum(),
                            rate=hit[m].mean(),
                            gain_vs_pair=delta.mean(),
                            low=low,
                            high=high,
                            lead_damage=np.median(t[good]) / 64 if good.any() else np.nan,
                            lead_shot=np.median(shot[good]) / 64 if good.any() else np.nan,
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapduowatch.csv", index=False)
    print(out.query("scope=='all' or (scope=='opposed' and model=='mixed')").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
