"""Do retake updates help before the score or health changes?
Compare all held probabilities on the same still-contested cuts.
Count the first qualifying alert in each round before the first
observed defusing flag. Time to that flag is a label only.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from gapdouble16 import setup
from history16 import OUT, development, load_forecasts


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    with np.load(OUT / "fusepulse-local.npz") as z:
        r, tick, age = z["r"], z["tick"], z["age"]
        hp = z["x"][:, -1, :, 5]
    with np.load(OUT / "fusekit-local.npz") as z:
        plants = z["r"]
        start = z["tick"]
        first = z["x"][:, -1, :, 5]
    with np.load(OUT / "fuseclock-local.npz") as z:
        np.testing.assert_array_equal(plants, z["r"])
        wait = z["wait"]
    rows = []
    for split in ("maps", "teams", "extra"):
        pool = (plants >= n) == (split == "extra")
        use = (r >= n) == (split == "extra")
        idx = r[use]
        j = np.searchsorted(plants, idx)
        np.testing.assert_array_equal(idx, plants[j])
        np.testing.assert_array_equal(tick[use], start[j] + 64 * age[use])
        y = 1 - d.win.to_numpy()[idx]
        seconds = age[use]
        with np.load(OUT / f"fusevalue-{split}-local.npz") as z:
            np.testing.assert_array_equal(plants[pool], z["r"])
            opening = (z["win_lean_full_5"] + z["win_direct_full_5"]) / 2
            anchor = opening[np.searchsorted(z["r"], idx)]
        with np.load(OUT / f"fuseflow-{split}-local.npz") as z:
            np.testing.assert_array_equal(idx, z["r"])
            pred = {k: z[k] for k in ("strength", "simple", "direct", "blend")}
        pred["plant"] = anchor
        same = ((hp[use] > 0) == (first[j] > 0)).all(1)
        undamaged = (hp[use] == first[j]).all(1)
        for scope, m in dict(
            all=idx >= 0,
            same=same,
            undamaged=undamaged,
            unchanged5=undamaged & (seconds == 5),
            early=seconds <= 5,
            late=seconds >= 15,
        ).items():
            diff = setup(d, idx[m])
            score = {k: (v[m] - y[m]) ** 2 for k, v in pred.items()}
            for k, v in pred.items():
                row = dict(
                    split=split,
                    scope=scope,
                    model=k,
                    n=m.sum(),
                    rounds=len(np.unique(idx[m])),
                    rate=y[m].mean(),
                    forecast=v[m].mean(),
                    brier=score[k].mean(),
                )
                for ref in ("plant", "strength", "simple", "direct"):
                    row.update({ref + "_" + s: g for s, g in diff(score[ref] - score[k]).items()})
                rows.append(row)
        before = (wait[j] < 0) | (wait[j] > 64 * seconds)
        for cut in (0.5, 0.65, 0.8):
            for scope, m in dict(first=before, new=before & (anchor < cut)).items():
                for k in ("blend", "simple", "direct"):
                    v = pred[k]
                    sel = choose(idx, seconds, m & (v >= cut))
                    hit = sel[y[sel] > 0]
                    if not len(hit):
                        continue
                    lead = wait[j[hit]] / 64 - seconds[hit]
                    assert (lead > 0).all()
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            model=k,
                            n=len(sel),
                            cut=cut,
                            eligible=len(np.unique(idx[m])),
                            hits=len(hit),
                            false=len(sel) - len(hit),
                            same=same[sel].sum(),
                            rate=y[sel].mean(),
                            forecast=v[sel].mean(),
                            lead=np.median(lead),
                            lead_over_five=(lead > 5).sum(),
                        )
                    )
                    if cut == 0.65 and scope == "new" and k == "blend":
                        for correct in (1, 0):
                            cases = sel[y[sel] == correct]
                            if not len(cases):
                                continue
                            q = cases[np.argmax(v[cases] - anchor[cases])]
                            f = d.iloc[idx[q]]
                            print(
                                split,
                                f.demo,
                                f["round"],
                                tick[use][q],
                                seconds[q],
                                anchor[q],
                                v[q],
                                y[q],
                                wait[j[q]],
                                same[q],
                            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "fusealarm.csv", index=False)
    print(
        out.query("model=='blend' and scope in ('same','undamaged','unchanged5')")[
            [
                "split",
                "scope",
                "n",
                "brier",
                "plant_gain",
                "plant_low",
                "plant_high",
                "simple_gain",
                "simple_low",
                "simple_high",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
