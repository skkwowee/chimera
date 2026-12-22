"""Yarrow. Calibration of predicted sight then damage with that rival.
On each round stop at the first named screen and encounter combination
above threshold. Refreshing a screen can occur while another combat is
in progress. Lead covers either participant's new fire or gun damage.
"""

import numpy as np
import pandas as pd
from rubyscore16 import first
from yarrowscore16 import OUT, bootstrap, development, load, targets
from yarrowwindow16 import WINDOW, path


def main():
    z, _ = load()
    t = targets(z)
    d = development()[0]
    with np.load(WINDOW) as f:
        eye = f["target"]
    with np.load(path("strict", "window")) as f:
        i = f["idx"]
        p = f["pred"][:, :1620].reshape(-1, 10, 162)[:, :, 152:]
    with np.load(path("strict", "separate")) as f:
        np.testing.assert_array_equal(i, f["idx"])
        q = f["pred"][:, :1620].reshape(-1, 10, 162)[:, :, 152:]
    r = z["r"][i]
    rows = []
    for sel in ("any", "out", "in"):
        ok = np.arange(10) < 5
        prob = p if sel == "any" else p * (ok if sel == "out" else ~ok)
        top = prob.reshape(len(i), -1).argmax(1)
        a, k = top // 10, top % 10
        rival = 5 * (a < 5) + k % 5
        pred = p[np.arange(len(i)), a, k]
        ref = q[np.arange(len(i)), a, k]
        early = t["lag"][i, a] <= 32
        match = (eye[i, a] == k) & ~early
        code = t["code"][i, a]
        same = (code < 140) & ~early & (code // 7 % 5 == k % 5)
        right = match & same
        lead = np.minimum.reduce([t[key][i, v] for key in ["lag", "shots"] for v in (a, rival)])
        for cut in (0.05, 0.1, 0.2, 0.3):
            g = np.flatnonzero(prob.reshape(len(i), -1).max(1) >= cut)
            if len(g) < 20:
                continue
            j = g[first(r[g], z["tick"][i[g]], pred[g])]
            yes = j[right[j]]
            if len(yes) == 0:
                continue
            rows.append(
                dict(
                    mode=sel,
                    cut=cut,
                    n=len(j),
                    rounds=len(np.unique(r)),
                    screen=match[j].sum(),
                    contact=same[j].sum(),
                    hits=len(yes),
                    false=len(j) - len(yes),
                    mean=pred[j].mean(),
                    observed=right[j].mean(),
                    reference=ref[j].mean(),
                    lead=np.median(lead[yes]) / 64,
                    second=(lead[yes] >= 64).sum(),
                    **bootstrap(d, r[j])((ref[j] - right[j]) ** 2 - (pred[j] - right[j]) ** 2),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "yarrowcalls.csv", index=False, float_format="%.9f")
    print(df.head(4).to_string(index=False))


if __name__ == "__main__":
    main()
