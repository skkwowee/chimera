"""Exploratory round corrections from predicted concentration at first quiet frame.
No coefficient fit. All updates start at the cutoff, never before. Carry the first
value forward, or separately refresh on each eligible window. Other rows unchanged.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from gapcall16 import choose
from history16 import OUT, development, load_forecasts
from order16 import interval, weights


def signals(h, split):
    z = np.load(OUT / f"gaptimely-{split}-local.npz")
    r, e, i, j = [z[k] for k in ("r", "e", "i", "j")]
    p = np.load(OUT / f"gappool-{split}-local.npz")["total"]
    x = h[r, -1]
    live = x[:, :, 5] > 0
    counts = live.reshape(-1, 2, 5).sum(2)
    np.testing.assert_array_equal(np.bincount(e), counts.prod(1))
    near = np.exp(-np.linalg.norm(x[e, i, :3] - x[e, j, :3], axis=1) / 800)
    aim = np.exp(-degrees(x) / 15)
    aligned = near * (aim[e, i, j] + aim[e, j, i])
    sight = np.load(OUT / "pastview-local.npz")["possible"][r, -1]
    seen = sight[e, i, j].astype(float) + sight[e, j, i]

    def concentration(score):
        load = np.zeros((len(r), 10))
        for slot in (i, j):
            np.add.at(load, (e, slot), score)
        mass = load.reshape(-1, 2, 5)
        share = mass / mass.sum(2, keepdims=True)
        hhi = (share**2).sum(2)
        return hhi[:, 0] - hhi[:, 1] - 1 / counts[:, 0] + 1 / counts[:, 1]

    # Redistribute probabilities among pairs within each snapshot. This preserves
    # all scores but destroys the link between a score and a specific pair.
    perm = np.lexsort((np.random.default_rng(16).random(len(e)), e))
    np.testing.assert_array_equal(e[perm], e)
    return r, dict(
        learned=concentration(p),
        distance=concentration(near),
        aim=concentration(aligned),
        visibility=concentration(aligned * (1 + seen)),
        shuffle=concentration(p[perm]),
    )


def main():
    d = load_forecasts()[0]
    h = development()[1]
    y = d.win.to_numpy()
    w = weights(d)
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    time = d.seconds.to_numpy()
    rows = []
    for split in ("teams", "maps"):
        r, bank = signals(h, split)
        ref = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"].astype(float)
        first = choose(rd[r], time[r], np.ones(len(r), bool))
        lookup = np.full(rd.max() + 1, -1)
        lookup[rd[r[first]]] = first
        source = lookup[rd]
        age = time - time[r[source]]
        valid = (source >= 0) & (age >= 0)
        assert valid.sum() >= 772 and (valid & (age == 0)).sum() == 772
        learned = {}
        for name, signal in bank.items():
            for mode, idx, origin in [
                ("first", r[first], first),
                ("ten", np.where(valid & (age <= 10))[0], source[valid & (age <= 10)]),
                ("carry", np.where(valid)[0], source[valid]),
                ("refresh", r, np.arange(len(r))),
            ]:
                assert (rd[idx] == rd[r[origin]]).all() and (time[idx] >= time[r[origin]]).all()
                pred = ref.copy()
                pred[idx] = np.clip(ref[idx] + 0.1 * signal[origin], 0, 1)
                change = (ref - y) ** 2 - (pred - y) ** 2
                if name == "learned":
                    learned[mode] = change
                contrast = interval(d, w, learned[mode] - change)
                values = pd.Series(w * change).groupby(d.series.to_numpy()).sum().sort_values()
                mass = pd.Series(w).groupby(d.series.to_numpy()).sum()
                rest = values.index[:-2]
                rows.append(
                    dict(
                        split=split,
                        model=name,
                        mode=mode,
                        windows=len(idx),
                        brier=w @ ((pred - y) ** 2),
                        learned_advantage=contrast["gain"],
                        adv_low=contrast["lower"],
                        adv_high=contrast["upper"],
                        omit_best_two=values.loc[rest].sum() / mass.loc[rest].sum(),
                        local_gain=change[idx].mean(),
                        mean_change=np.abs(pred[idx] - ref[idx]).mean(),
                        **interval(d, w, change),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "gapcarry.csv", index=False)
    print(df.query("model=='learned' or mode=='ten'").round(7).to_string(index=False))


if __name__ == "__main__":
    main()
