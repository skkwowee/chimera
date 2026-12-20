"""T minus CT concentration vs incumbent residual over quiet snapshots.
Ranks reflect available quiet cutoffs, not fixed seconds. Later pools
rank 4 onward with unit weight per round. Matched restricts to rounds
having >=4 quiet observations, a retrospective selection. Lag is previous
eligible, first is earliest eligible. Bootstrap series, fixed predictor SD.
Changes compare current and initial slopes on the same rounds and draws.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    rows = []
    for split in ["teams", "maps"]:
        z = np.load(OUT / f"gappool-{split}-local.npz")
        keys = np.load(OUT / f"gaptimely-{split}-local.npz")
        r, e, i, j = [keys[k] for k in ["r", "e", "i", "j"]]
        np.testing.assert_array_equal(keys["forward"], z["forward"])
        assert len(r) == 8854 and max(r) < len(d)
        f = d.iloc[r]
        rd = f.groupby(["series", "demo", "round"]).ngroup().to_numpy()
        series = pd.factorize(f.series)[0]
        boot = np.random.default_rng(16).multinomial(16, np.ones(16) / 16, size=5000)
        p = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"][r]
        residual = f.win.to_numpy() - p
        score = z["total"]
        load = np.zeros((len(r), 10))
        for slot in [i, j]:
            np.add.at(load, (e, slot), score)
        share = load.reshape(-1, 2, 5) / np.bincount(e, weights=score)[:, None, None]
        np.testing.assert_allclose(share.sum(2), 1)
        hhi = (share**2).sum(2)
        signed = hhi[:, 0] - hhi[:, 1]
        sec = f.seconds.to_numpy()
        order = np.lexsort((sec, rd))
        count = np.bincount(rd)
        start = np.r_[0, count.cumsum()[:-1]]
        pos = np.argsort(order)
        rank = pos - start[rd] + 1
        initial = order[start[rd]]
        prev = order[np.maximum(pos - 1, start[rd])]
        assert ((rank == 1) | (sec > sec[prev])).all()
        for scope, mask in dict(available=r >= 0, matched=count[rd] >= 4).items():
            for label, take in dict(
                first=rank == 1, second=rank == 2, third=rank == 3, fourth=rank == 4, later=rank >= 4
            ).items():
                idx = np.flatnonzero(mask & take)
                w = 1 / np.bincount(rd[idx])[rd[idx]]
                base = initial[idx]

                def stats(x, y, w=w, idx=idx, series=series, boot=boot):
                    x = x - np.average(x, weights=w)
                    x = x / np.sqrt(np.average(x * x, weights=w))
                    y = y - np.average(y, weights=w)
                    corr = np.average(x * y, weights=w) / np.sqrt(np.average(y * y, weights=w))
                    mass = np.zeros((16, 5))
                    np.add.at(mass, series[idx], np.c_[np.ones(len(idx)), x, y, x * x, x * y] * w[:, None])
                    n, a, b, u, q = np.vstack([mass.sum(0), boot @ mass]).T
                    return corr, (n * q - a * b) / (n * u - a * a)

                _, ref = stats(signed[base], residual[base])
                for signal, jj in dict(now=idx, lag=prev[idx], initial=base).items():
                    if label == "first" and signal != "now":
                        continue
                    corr, _ = stats(signed[jj], signed[idx])
                    _, b = stats(signed[jj], residual[idx])
                    low, high = np.quantile(b[1:], [0.025, 0.975])
                    diff = b - ref
                    dl, dh = np.quantile(diff[1:], [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            stage=label,
                            signal=signal,
                            windows=len(idx),
                            rounds=np.unique(rd[idx]).size,
                            mean_seconds=np.average(sec[idx], weights=w),
                            gap=np.average(sec[idx] - sec[jj], weights=w),
                            persistence=corr,
                            slope=b[0],
                            low=low,
                            high=high,
                            vs_first=diff[0],
                            diff_low=dl,
                            diff_high=dh,
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gappersist.csv", index=False)
    print(out.query("scope=='matched' and (signal!='initial' or stage=='later')").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
