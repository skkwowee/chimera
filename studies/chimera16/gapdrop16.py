"""Descriptive leverage audit of the development gapshift 0.1 correction.

Keep original series/round weights. Each row describes the indicated set,
its contribution to full-population gain and the gain on its complement
renormalized by retained mass. Series are ranked by absolute contribution.
Outcome-ranked removals are diagnostic only. Top 1% ranks absolute forecast
shifts as in gapshift16. Earliest and repeats refer to windows in that tail,
not to all forecasts in their rounds. No thresholds are fitted here.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from order16 import weights


def main():
    dev = load_forecasts()[0]
    w = weights(dev)
    y = dev.win.to_numpy()
    rd = dev.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    series = dev.series.to_numpy()
    maps = dev["map"].to_numpy()
    sec = dev.seconds.to_numpy()
    ref = pd.read_csv(OUT / "gapshift.csv").query("scale==.1 and model=='forward' and control=='state'")
    rows = []
    for split in ("teams", "maps"):
        p = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"].astype(float)
        with np.load(OUT / f"gaprace-{split}-local.npz") as z:
            r = z["r"]
            delta = z["forward"] - z["state"]
        q = p.copy()
        shift = delta[:, 0] - delta[:, 1]
        q[r] = np.clip(p[r] + 0.1 * shift, 0, 1)
        gain = (p - y) ** 2 - (q - y) ** 2
        weighted = w * gain
        total = weighted.sum()
        target = ref.loc[ref.split == split].set_index("scope").gain
        np.testing.assert_allclose(total, target["all"], rtol=0, atol=1e-12)
        eligible = np.zeros(len(dev), bool)
        eligible[r] = True
        tail = np.zeros_like(eligible)
        top = r[np.argsort(-abs(shift), kind="stable")[: int(np.ceil(0.01 * len(r)))]]
        tail[top] = True
        counts = np.bincount(rd[tail], minlength=rd.max() + 1)
        affected = counts[rd] > 0
        np.testing.assert_allclose(weighted[~affected].sum(), target["other_rounds"], rtol=0, atol=1e-12)
        first = np.zeros_like(eligible)
        order = top[np.argsort(sec[top], kind="stable")]
        first[order[np.unique(rd[order], return_index=True)[1]]] = True
        assert np.array_equal(tail & ~first, tail ^ first)

        def record(axis, group, m, weighted=weighted, total=total, split=split, eligible=eligible, tail=tail):
            value = weighted[m].sum()
            mass = w[m].sum()
            remaining = total - value
            rows.append(
                dict(
                    split=split,
                    axis=axis,
                    group=group,
                    windows=m.sum(),
                    eligible=(m & eligible).sum(),
                    rounds=np.unique(rd[m]).size,
                    eligible_rounds=np.unique(rd[m & eligible]).size,
                    series=np.unique(series[m]).size,
                    tail_windows=(m & tail).sum(),
                    tail_rounds=np.unique(rd[m & tail]).size,
                    mass=mass,
                    contribution=value,
                    share=value / total,
                    remaining_full=remaining,
                    remaining_normalized=remaining / (1 - mass) if mass < 1 - 1e-12 else np.nan,
                )
            )

        record("all", "all", np.ones(len(dev), bool))
        for name in np.unique(maps):
            record("map", name, maps == name)
        by = pd.Series(weighted).groupby(series).sum()
        for rank, key in enumerate(by.abs().sort_values(ascending=False).index, 1):
            record("series_abs_rank", rank, series == key)
        rounds = np.bincount(rd, weights=weighted)
        for label, score in dict(best=rounds, worst=-rounds, absolute=abs(rounds)).items():
            ranked = np.argsort(-score, kind="stable")
            for k in (1, 2, 5, 10, 20):
                record("round_" + label, k, np.isin(rd, ranked[:k]))
        for name, mask in dict(
            top_windows=tail,
            top_rounds=affected,
            other_windows_same_round=affected & ~tail,
            first_tail=first,
            repeat_tail=tail & ~first,
            one_tail_round=counts[rd] == 1,
            multiple_tail_round=counts[rd] >= 2,
            non_tail_round=~affected,
        ).items():
            record("tail", name, mask)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapdrop.csv", index=False)
    print(out.query("axis=='tail' or (axis=='round_best' and group in [1,5,10])").round(8).to_string(index=False))
    print(
        out.query("axis in ['map','series_abs_rank']")
        .groupby(["split", "axis"])
        .remaining_normalized.agg(["min", "max"])
    )


if __name__ == "__main__":
    main()
