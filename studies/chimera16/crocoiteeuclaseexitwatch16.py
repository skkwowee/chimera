"""Chronological first alert per opening. Pre-existing exposure is audited explicitly."""

import numpy as np
import pandas as pd
from crocoiteeuclaseexitnet16 import GRID
from crocoiteeuclaseexitreview16 import ACTOR, COND, FILE, OUT, estimates


def main():
    rows = []
    with np.load(FILE) as a, np.load(COND) as c, np.load(ACTOR) as b, np.load(GRID) as g:
        q, j, u = a["q"], a["j"], a["u"]
        n = len(np.unique(q))
        threat = g["x"][:, :, 59].sum(1)
        y = a["y"]
        kill = g["kill"]
        hurt = g["hurt"]
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            joint, _ = estimates(a, c, b, key)
            for mode in ("direct", "conditional", "blend"):
                p = joint[mode]
                for label, col, cuts in (
                    ("exit", 0, [0.2, 0.3, 0.4, 0.5, 0.6]),
                    ("exposed_exit", 0, [0.2, 0.3, 0.4, 0.5, 0.6]),
                    ("third", 3, [0.02, 0.05, 0.1, 0.2]),
                    ("trade", 4, [0.05, 0.1, 0.15, 0.2]),
                ):
                    target = y[:, [8, 9, 10, 11, 6][col]] > 0
                    prob = p[:, col]
                    ok = threat > 0 if label == "exposed_exit" else q >= 0
                    order = np.lexsort((u, -prob, j, q))
                    for cut in cuts:
                        ix = order[ok[order] & (prob[order] >= cut)]
                        if not len(ix):
                            continue
                        ix = ix[np.unique(q[ix], return_index=True)[1]]
                        hit = ix[target[ix]]
                        miss = ix[~target[ix]]
                        lag = kill[hit]
                        rows.append(
                            dict(
                                split=split,
                                mode=mode,
                                label=label,
                                cut=cut,
                                n=n,
                                alerts=len(ix),
                                coverage=len(ix) / n,
                                hits=len(hit),
                                false_alerts=len(miss),
                                forecast=prob[ix].mean(),
                                observed=target[ix].mean(),
                                median_to_kill=np.median(lag) / 64 if len(hit) else np.nan,
                                lead_half=(lag > 32).sum(),
                                median_to_hurt=np.median(hurt[hit]) / 64 if label == "third" and len(hit) else np.nan,
                                no_kill=(kill[miss] > 64).sum(),
                                exposed_start=(threat[hit] > 0).sum(),
                                held=y[miss, 9].sum(),
                                dropped=y[miss, 10].sum(),
                            )
                        )
                        if (
                            split == "strict"
                            and mode == "blend"
                            and ((label == "exposed_exit" and cut == 0.3) or (label == "third" and cut == 0.05))
                        ):
                            for group in (hit[lag > 32], miss[kill[miss] <= 64], miss[kill[miss] > 64]):
                                for h in group[:2]:
                                    print(
                                        label,
                                        q[h],
                                        j[h],
                                        u[h],
                                        prob[h],
                                        threat[h],
                                        kill[h].clip(max=65),
                                        hurt[h].clip(max=65),
                                        y[h, [8, 9, 10, 11, 6]],
                                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseexitwatch.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
