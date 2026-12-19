"""Development T listener yaw at a hidden CT step by bomb possession.

Use last snapshot strictly before onset with exactly one live T holding C4,
time at sound since freeze end, and survivor-selected in-radius pulse pairs.
Within-step matching picks one noncarrier by preturn and initial geometry.
Site sensitivity uses only stable carriers, historical forkpath coverage and
steps within 0.25s of cutoff-1s. Fix site nearest carrier at cutoff-2s.
Report each listener's distance gains in adjacent seconds, not exact onset
effects. Prior-round site estimates, not actual intended route or receipt.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    with np.load(OUT / "pulsefeatures-local.npz") as f:
        x = f["core"]
        r, e = np.where(x[:, :25, 2] > 0)
        lag = (128 * x[r, e, 4]).astype(int)
        t = 15 - lag // 32
        assert ((16 - t) * 32 > lag).all() and (lag > 32).all()
        inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, :, :5, 0]
        use = (inv[r, t].sum(1) == 1) & (h[r, t, 0, 13] == 0)
        r, e, lag, t = [a[use] for a in (r, e, lag, t)]
        i = e // 5
        j = 5 + e % 5
        owner = inv[r, t].argmax(1)
        assert (h[r, t, owner, 5] > 0).all()
        carrier = i == owner
        pre = f["before"][r, e, 1] * 90
        post = f["actual"][r, e, 1] * 90
        angle = np.degrees(np.arccos(x[r, e, 5].clip(-1, 1)))
        distance = -700 * np.log(x[r, e, 3])
    late = d.seconds.to_numpy()[r] - lag / 64 >= 60
    step = 10 * r + j
    pairs = pd.DataFrame(dict(step=step, carrier=carrier)).reset_index()
    joined = pairs[carrier].merge(pairs[~carrier], on="step")
    a, b = joined.index_x.to_numpy(), joined.index_y.to_numpy()

    def diff(v):
        return abs(v[a] - v[b])

    good = (diff(angle) <= 30) & (diff(distance) <= 300) & (diff(pre) <= 15)
    cost = diff(angle) / 30 + diff(distance) / 300 + diff(pre) / 15
    p = pd.DataFrame(dict(a=a, b=b, cost=cost))[good].sort_values("cost").drop_duplicates("a")
    match = np.zeros(len(r), bool)
    match[p.a] = True
    match[p.b] = True
    with np.load(OUT / "forkpath-local.npz") as fork:
        known = fork["source"][r]
        assert (known < d["round"].to_numpy()[r]).all()
        stable = inv[r, -5:, owner].all(1)
        site = (known > 0) & stable & (abs(lag - 64) <= 16)
        z = fork["dist"]
        choice = z[r, :, 0, owner, 0].argmin(1)
        path = z[r, choice, :, i, 0]
    rows = []
    for label, mask in [("all", r >= 0), ("matched", match), ("site", site), ("site_matched", site & match)]:
        for split, base in [("pooled", r >= 0), ("scored", r < n), ("extra", r >= n)]:
            for phase, k in [("early", ~late), ("late", late)]:
                for held in [0, 1]:
                    m = mask & base & k & (carrier == held)
                    if not m.any():
                        continue
                    delta = -np.diff(path[m], axis=1).mean(0) if label.startswith("site") else [np.nan, np.nan]
                    rows.append(
                        dict(
                            sample=label,
                            split=split,
                            phase=phase,
                            carrier=held,
                            pairs=m.sum(),
                            windows=np.unique(r[m]).size,
                            angle=angle[m].mean(),
                            dist=distance[m].mean(),
                            pre=pre[m].mean(),
                            post=post[m].mean(),
                            net=(post[m] - pre[m]).mean(),
                            turn=(post[m] > 13.5).mean(),
                            away=(post[m] < -13.5).mean(),
                            prior_progress=delta[0],
                            later_progress=delta[1],
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "carrierstep.csv", index=False, float_format="%.6f")
    print(df[(df.split == "pooled") | (df["sample"] == "matched")].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
