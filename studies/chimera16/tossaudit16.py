"""Named transfer calls on the first qualifying live release in a round.
Threshold joint probability rather than confidence conditional on a pickup.
Demo inventory discrepancies only enter after prediction, as sensitivity checks.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from gapdouble16 import setup
from history16 import OUT, development, load_forecasts
from tosschoice16 import labels, releases


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    r, tick, _, _, clock, _, ok = releases()
    y, w, p = labels()
    with np.load(OUT / "tossfuture-local.npz") as z:
        np.testing.assert_array_equal((r, tick), (z["r"], z["tick"]))
        assert list(z["delays"][-2:]) == [128, 320]
        held = z["carrier"][:, -2:, :5]
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        ix = np.flatnonzero(use)
        rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r[use]]
        with np.load(OUT / f"tosschoice-{split}-local.npz") as z:
            np.testing.assert_array_equal((r[use], tick[use]), (z["r"], z["tick"]))
            for model in ("distance", "release", "move", "other_move"):
                prob = z[model][:, 1:]
                pick = prob.argmax(1)
                confidence = prob.max(1)
                for threshold in (0.4, 0.6, 0.8, 0.9):
                    a = choose(rd, clock[use], confidence >= threshold)
                    if not len(a):
                        continue
                    j = ix[a]
                    assert ok[j, pick[a]].all()
                    hit = y[j] & (p[j] == pick[a])
                    hold = held[j, :, pick[a]]
                    dt = w[j][hit] / 64
                    row = dict(
                        split=split,
                        model=model,
                        threshold=threshold,
                        rounds=len(np.unique(rd)),
                        calls=len(j),
                        forecast=confidence[a].mean(),
                        hits=hit.sum(),
                        wrong_name=(y[j] & ~hit).sum(),
                        no_fast=(~y[j]).sum(),
                        precision=hit.mean(),
                        median_lead=np.median(dt) if dt.size else np.nan,
                        over_half=(dt > 0.5).sum(),
                        same_two=(hit & hold[:, 0]).sum(),
                        same_five=(hit & hold[:, 1]).sum(),
                        absent_log_two=((w[j] < 0) & hold[:, 0]).sum(),
                    )
                    row.update(
                        {"hit_" + k: v for k, v in setup(d, r[j])(hit.astype(float)).items() if k in ("low", "high")}
                    )
                    rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "tossaudit.csv", index=False)
    print(out.query("model=='move'").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
