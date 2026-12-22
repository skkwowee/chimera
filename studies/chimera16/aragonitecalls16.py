"""Aragonite. First named calls per round for spectator review only."""

import numpy as np
import pandas as pd
from aragonitescore16 import FILE, OUT, development, load


def main():
    z = load()
    d = development()[0].iloc[z["r"]]
    with np.load(FILE) as f:
        for k in ("r", "tick"):
            np.testing.assert_array_equal(f[k], z[k])
        p = f["p"]
    rows = []
    for kind, q, cuts in [("untraded", p[:, :, 0], [0.25, 0.5, 0.65]), ("traded", p[:, :, 1], [0.05, 0.1])]:
        prob = q.max(1)
        who = q.argmax(1)
        right = (z["dst"] == who) & (z["trade"] == (kind == "traded"))
        for cut in cuts:
            a = np.flatnonzero(prob >= cut)
            if not len(a):
                continue
            b = a[np.unique(z["r"][a], return_index=True)[1]]
            hit = b[right[b]]
            if not len(hit):
                continue
            lead = z["lag"][hit] / 64
            rows.append(
                dict(
                    kind=kind,
                    cut=cut,
                    n=len(b),
                    rounds=len(np.unique(z["r"])),
                    hits=len(hit),
                    miss=len(b) - len(hit),
                    pred=prob[b].mean(),
                    rate=len(hit) / len(b),
                    median=np.median(lead),
                    half=(lead >= 0.5).sum(),
                    one=(lead >= 1).sum(),
                )
            )
            i = hit[lead.argmax()]
            print(
                kind,
                cut,
                d.iloc[i].pair,
                d.iloc[i]["map"],
                d.iloc[i]["round"],
                z["tick"][i],
                z["src"][i],
                who[i],
                prob[i],
                lead.max(),
                z["back"][i],
                z["win"][i],
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "aragonitecalls.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
