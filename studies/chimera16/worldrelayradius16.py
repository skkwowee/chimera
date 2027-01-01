"""Descriptive yaw discontinuities at nominal postplant step range."""

import numpy as np
import pandas as pd
import torch
from history16 import OUT, load_forecasts


def run():
    d = pd.read_pickle(OUT / "steporient-local.pkl")
    maps = load_forecasts()[0][["series", "demo", "map"]].drop_duplicates()
    d = d.merge(maps, on=["series", "demo"], validate="m:1", how="left")
    assert d["map"].notna().all()
    d["change"] = d.post - d.pre
    outcomes = ["previous", "pre", "early", "late", "post", "change", "gain"]
    rows = []
    for scope, keep in [("prior", d.hidden), ("quiet", d.stays & d.nofire)]:
        for width in [150, 300]:
            z = d[keep & ((d.distance - 1100).abs() < width) & (d.source <= 350) & (d.listener <= 350)]
            s = np.unique(z.series, return_inverse=True)[1]
            rng = np.random.default_rng(16)
            counts = rng.multinomial(len(np.unique(s)), np.ones(s.max() + 1) / (s.max() + 1), size=3000)

            def gpu(v):
                return torch.as_tensor(v, device="cuda", dtype=torch.float64)

            weights = gpu(np.vstack([np.ones(s.max() + 1), counts]))

            def estimate(mask, adjusted, s=s, z=z, weights=weights, width=width):
                a = z[mask]
                g = (a.distance.to_numpy() - 1100) / width
                inside = g <= 0
                x = np.c_[np.ones(len(g)), inside, g, inside * g]
                if adjusted:
                    x = np.c_[
                        x,
                        a.source / 250,
                        a.listener / 250,
                        a.angle / 90,
                        a.height / 100,
                        a.ct,
                        pd.get_dummies(a["map"], drop_first=True, dtype=float).to_numpy(),
                    ]
                x = x.astype(float)
                y = a[outcomes].to_numpy()
                k = x.shape[1]
                blocks = np.zeros((weights.shape[1], k, k + len(outcomes)))
                for j in np.unique(s[mask]):
                    take = s[mask] == j
                    blocks[j] = x[take].T @ ((1 - abs(g[take, None])) * np.c_[x[take], y[take]])
                b = (weights @ gpu(blocks.reshape(len(blocks), -1))).reshape(-1, k, k + len(outcomes))
                coef = (
                    torch.linalg.solve(
                        b[:, :, :k] + torch.eye(k, device="cuda", dtype=torch.float64) * 1e-8, b[:, :, k:]
                    )[:, 1]
                    .cpu()
                    .numpy()
                )
                np.testing.assert_allclose(
                    coef[0],
                    np.linalg.lstsq(x * np.sqrt(1 - abs(g[:, None])), y * np.sqrt(1 - abs(g[:, None])), rcond=None)[0][
                        1
                    ],
                    atol=1e-4,
                )
                return coef

            for adjusted in [False, True]:
                flag = z.step.to_numpy(bool)
                on = estimate(flag, adjusted)
                off = estimate(~flag, adjusted)
                for label, v in [("step", on), ("silent", off), ("difference", on - off)]:
                    low, high = np.quantile(v[1:], [0.025, 0.975], axis=0)
                    for j, name in enumerate(outcomes):
                        rows.append(
                            dict(
                                scope=scope,
                                width=width,
                                adjusted=adjusted,
                                sample=label,
                                metric=name,
                                series=s.max() + 1,
                                step=flag.sum(),
                                silent=(~flag).sum(),
                                jump=v[0, j],
                                low=low[j],
                                high=high[j],
                            )
                        )
    df = pd.DataFrame(rows)
    print(
        df[df.adjusted & (df["sample"] != "silent") & df.metric.isin(["pre", "post", "change"])].to_string(index=False)
    )
    df.to_csv(OUT / "worldrelayradius16_scores.csv", index=False, float_format="%.7f")


if __name__ == "__main__":
    run()
