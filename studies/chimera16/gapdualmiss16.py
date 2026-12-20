"""First forward .30 pair alert per eligible round. All times from cutoff.
Any opposing firearm damage in +1..192 ticks. Miss groups are exclusive:
other damage involving at least one named player, only unrelated damage,
discharge without damage, or no discharge. Both participants can separately
have damage with different opponents. First includes simultaneous pairs.
No discharge means no observed firearm shot before horizon or round end.
"""

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from gapcall16 import choose
from history16 import OUT, load_forecasts


def median(x):
    return np.median(x[x <= 192]) / 64 if (x <= 192).any() else np.nan


def main():
    d = load_forecasts()[0]
    stop = round_limits(d)
    ref = pd.read_csv(OUT / "gapdual.csv").query("model=='forward' and policy=='0.3'").set_index("split")
    rows = []
    for split in ["teams", "maps"]:
        z = np.load(OUT / f"gapdual-{split}-local.npz")
        r, e, i, j, p = [z[key] for key in ["r", "e", "i", "j", "forward"]]
        f = d.iloc[r]
        rd = f.groupby(["series", "demo", "round"]).ngroup().to_numpy()
        start = np.r_[0, np.bincount(e).cumsum()[:-1]]
        top = np.lexsort((j, i, -p, e))[start]
        np.testing.assert_array_equal(e[top], np.arange(len(r)))
        c = choose(rd, f.seconds.to_numpy(), p[top] >= 0.30)
        a = np.arange(len(c))
        u, v = i[top[c]], j[top[c]]
        r = r[c]
        shot = np.load(OUT / "nextfire-local.npy")[r]
        gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]
        assert (shot <= stop[r, None]).all() and (gun <= stop[r, None, None]).all()
        shot = np.where(shot > 0, shot, 193)
        gun = np.where((gun > 0) & (gun <= 192), gun, 193)
        first = shot.min(1)
        named_shot = np.minimum(shot[a, u], shot[a, v])
        damage = gun.min((1, 2))
        pair = np.minimum(gun[a, u, v], gun[a, v, u])
        touch = np.minimum(gun.min(1), gun.min(2))
        tu, tv = touch[a, u], touch[a, v]
        named = np.minimum(tu, tv)
        assert (first <= damage).all()
        good = pair <= 192
        miss = ~good
        assert (len(c), good.sum()) == tuple(ref.loc[split, ["calls", "hits"]])
        groups = dict(
            shared=miss & (named <= 192),
            unrelated=miss & (named > 192) & (damage <= 192),
            no_damage=miss & (first <= 192) & (damage > 192),
            silent=first > 192,
        )
        assert np.array_equal(sum(groups.values()), miss)
        for name, m in dict(all=a >= 0, correct=good, miss=miss, **groups).items():
            if not m.any():
                continue
            rows.append(
                dict(
                    split=split,
                    group=name,
                    calls=m.sum(),
                    series=d.series.iloc[r[m]].nunique(),
                    short=(stop[r[m]] < 192).sum(),
                    score=p[top[c[m]]].mean(),
                    shot=(first[m] <= 192).sum(),
                    named_shot=(named_shot[m] <= 192).sum(),
                    named_fired_first=((named_shot[m] == first[m]) & (first[m] <= 192)).sum(),
                    damage=(damage[m] <= 192).sum(),
                    named_damage=(named[m] <= 192).sum(),
                    either_named_first=((named[m] == damage[m]) & (damage[m] <= 192)).sum(),
                    both_named_damage=(np.maximum(tu[m], tv[m]) <= 192).sum(),
                    pair_first=((pair[m] == damage[m]) & good[m]).sum(),
                    shot_under_half=(first[m] < 32).sum(),
                    shot_one_plus=((first[m] >= 64) & (first[m] <= 192)).sum(),
                    shot_s=median(first[m]),
                    named_shot_s=median(named_shot[m]),
                    damage_s=median(damage[m]),
                    named_damage_s=median(named[m]),
                    pair_s=median(pair[m]),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapdualmiss.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
