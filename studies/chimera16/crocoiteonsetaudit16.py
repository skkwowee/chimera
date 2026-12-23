"""Score all ten slots at impact. Pair-specific outcomes focus on
the victim's teammates. Off-line requires no line to the shooter
in three snapshots. Quiet excludes own shot or HP damage over
the prior half second and any current line to an opponent. Held
requires less than three degrees change in each of the last two
sampled intervals. Average players, landmarks, then rounds.
"""

import numpy as np
import pandas as pd
from crocoiteaidscore16 import plans
from crocoiteonsethead16 import FILE
from crocoiteonsetnet16 import FILE as OLD
from crocoiteonsetnet16 import g, m, targets
from crocoiteonsetscore16 import data, masks, scores
from crocoitescore16 import e
from johannseniteaudit16 import slot


def main():
    d, z, bank = data(FILE)
    with np.load(OLD) as f:
        for k in ("r", "t", "i", "j"):
            np.testing.assert_array_equal(z[k], f[k])
        for name in ("strict", "teams", "maps"):
            bank[name + "_previous"] = f[name + "_full"]
    groups, yaw = masks(z)
    y, lead = targets(z)
    actual = scores(y.astype(float), yaw)
    names = ["turn", "toward", "fire", "death", "return", "hurt"]
    rows = []
    for split in ("strict", "teams", "maps"):
        pred = {k.removeprefix(split + "_"): scores(v, yaw) for k, v in bank.items() if k.startswith(split + "_")}
        for scope, mask in groups.items():
            r, reduce = plans(z, mask.any(1))["round"]
            meta = d.iloc[r].reset_index(drop=True)
            err = {
                k: reduce((((p - actual) ** 2) * mask[:, :, None]).sum(1) / mask.sum(1).clip(1)[:, None])
                for k, p in pred.items()
            }
            for k, v in err.items():
                if k != "full":
                    ix = [0, 2, 3, 5] if scope == "all" else list(range(6))
                    g.summarize(
                        rows,
                        meta,
                        "onset",
                        split,
                        scope,
                        k + "_vs_full",
                        [names[j] for j in ix],
                        v[:, ix],
                        err["full"][:, ix],
                    )
            if scope in ("all", "held", "allies"):
                print(
                    split,
                    scope,
                    len(r),
                    {
                        k: v.mean(0).round(6).tolist()
                        for k, v in err.items()
                        if k in ("full", "previous", "independent", "coarse", "mute")
                    },
                )
            if scope not in ("held", "quiet", "open"):
                continue
            for j in (0, 1):
                prob = np.where(mask, pred["full"][:, :, j], -1)
                for cut in (0.25, 0.35, 0.5):
                    ids = e.first_crossing(z, prob.max(1), cut)
                    if not len(ids):
                        continue
                    u = prob[ids].argmax(1)
                    hit = actual[ids, u, j] > 0
                    rows.append(
                        dict(
                            panel="alert",
                            split=split,
                            scope=scope,
                            design="full",
                            endpoint=names[j],
                            n=len(ids),
                            eligible=len(r),
                            cut=cut,
                            hits=hit.sum(),
                            forecast=prob[ids, u].mean(),
                            observed=hit.mean(),
                            median_s=np.median(lead[ids[hit], u[hit]]) / 64 if hit.any() else np.nan,
                        )
                    )
                    if scope == "held" and j == 1 and split == "strict" and cut == 0.25:
                        for label in (True, False):
                            sel = ids[hit == label]
                            if not len(sel):
                                continue
                            q = sel[prob[sel].max(1).argmax()]
                            a = prob[q].argmax()
                            rr = d.iloc[z["r"][q]]
                            print(
                                rr.demo,
                                rr["round"],
                                z["t"][q],
                                slot(a),
                                slot(z["i"][q]),
                                prob[q, a],
                                lead[q, a],
                                actual[q, a],
                            )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteonsetaudit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
