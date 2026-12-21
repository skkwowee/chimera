"""Pressure versus the frozen development benchmark, with selection checks.

Flip the entire vector of gains for a held series at once. Use a common
set of all 2**16 signs across both splits, which share the same rounds.
Max absolute self-normalized sum across 21 variants x 2 splits. This
conditional symmetry diagnostic cannot correct for earlier searches,
shared training or correlation between series at the same tournament.

For review, use the first preplant change of at least five points per
round. Score the side favored by the change, which can still be the
underdog. A miss is a round lost by that side. Time to the end is a
retrospective quantity from the demo, never part of the model.
"""

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from finalaudit16 import losses, metrics
from gaplift16 import references
from history16 import OUT, development, load_forecasts
from order16 import weights
from scipy.special import expit, logit


def estimates(dev, split):
    w = weights(dev)
    y = dev.win.to_numpy()
    refs = references(split, y, w)
    p = refs["candidate"]
    out = {"base": p}
    with np.load(OUT / f"presswin-{split}-local.npz") as f:
        for key in f.files:
            if key == "base":
                continue
            q = p.copy()
            m = (p > 0) & (p < 1) & (f[key] != f["base"])
            q[m] = expit(logit(p[m]) + 0.5 * (f[key][m] - f["base"][m]))
            out[key] = q
    score = pd.read_csv(OUT / "presswin.csv")
    for _key, q in out.items():
        chk = score.query("split==@split and model==@_key and control=='base' and reference=='candidate'").iloc[0]
        np.testing.assert_allclose(w @ ((q - y) ** 2), chk.brier, atol=1e-11, rtol=0)
    return out, refs["retained"]


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    y = dev.win.to_numpy()
    w = weights(dev)
    np.testing.assert_array_equal(d.win[:n], y)
    sec = dev.seconds.to_numpy()
    stop = round_limits(dev) / 64
    keys = ["series", "demo", "round"]
    group = dev.groupby(keys).ngroup().to_numpy()
    pre = ~h[:n, -1, :, 13].any(1)
    live = (h[:n, -1, :, 5] > 0).reshape(n, 2, 5).sum(2)
    a, b = live.T
    s = pd.factorize(dev.series)[0]
    assert len(np.unique(s)) == 16
    allrows = []
    vectors = {}
    counts = np.random.default_rng(16).multinomial(16, np.full(16, 1 / 16), size=20000)
    for split in ["maps", "teams"]:
        out, retained = estimates(dev, split)
        p = out["base"]
        for k, q in out.items():
            np.testing.assert_array_equal(q[~pre], p[~pre])
            if k != "base":
                vectors[split, k] = np.bincount(s, w * ((p - y) ** 2 - (q - y) ** 2))
        q = out["contrast"]
        masks = dict(
            all=a >= 0,
            pre=pre,
            early=pre & (sec < 40),
            middle=pre & (sec >= 40) & (sec < 70),
            late=pre & (sec >= 70),
            tied5=pre & (a == 5) & (b == 5),
            t5_ct4=pre & (a == 5) & (b == 4),
            t4_ct5=pre & (a == 4) & (b == 5),
            small=pre & (a <= 3) & (b <= 3),
            t_ahead=pre & (a > b),
            ct_ahead=pre & (a < b),
        )
        for name in sorted(dev["map"].unique()):
            masks["map_" + name] = dev["map"].eq(name).to_numpy()
        for scope, mask in masks.items():
            for ctrl, base in (("candidate", p), ("retained", retained), ("reverse", out["reverse"])):
                if ctrl != "candidate" and scope != "all":
                    continue
                u = w * mask
                mass = u.sum()
                u /= mass
                v = np.bincount(s, u * ((base - y) ** 2 - (q - y) ** 2))
                den = counts @ np.bincount(s, u)
                nonzero = den > 0
                lo, hi = np.quantile((counts[nonzero] @ v) / den[nonzero], [0.025, 0.975])
                old = metrics(u @ losses(base, y))
                new = metrics(u @ losses(q, y))
                allrows.append(
                    dict(
                        split=split,
                        task="brier",
                        scope=scope,
                        model="contrast",
                        ref=ctrl,
                        n=mask.sum(),
                        rounds=np.unique(group[mask]).size,
                        weight=mass,
                        base=old[0],
                        brier=new[0],
                        gain=v.sum(),
                        low=lo,
                        high=hi,
                        contribution=mass * v.sum(),
                        series_up=(v > 0).sum(),
                        ref_ece=old[2],
                        ece=new[2],
                        bias=new[3],
                    )
                )
        for threshold in [0.05, 0.1]:
            ids = np.flatnonzero(pre & (abs(q - p) >= threshold))
            ids = ids[np.argsort(sec[ids], kind="stable")]
            idx = ids[np.unique(group[ids], return_index=True)[1]]
            for name, ix in (("any", idx), ("T", idx[q[idx] > p[idx]]), ("CT", idx[q[idx] < p[idx]])):
                side = q[ix] > p[ix]
                won = side == y[ix]
                allrows.append(
                    dict(
                        split=split,
                        task="review",
                        scope=name,
                        model="contrast",
                        ref="candidate",
                        cut=threshold,
                        n=len(ix),
                        rounds=np.unique(group[pre]).size,
                        hits=won.sum(),
                        misses=(~won).sum(),
                        mean_before=np.where(side, p[ix], 1 - p[ix]).mean(),
                        forecast=np.where(side, q[ix], 1 - q[ix]).mean(),
                        observed=won.mean(),
                        median_end=np.median(stop[ix]),
                        at_least_5=(stop[ix] >= 5).sum(),
                        brier=((q[ix] - y[ix]) ** 2).mean(),
                        gain=((p[ix] - y[ix]) ** 2 - (q[ix] - y[ix]) ** 2).mean(),
                    )
                )
            if split == "maps" and threshold == 0.05:
                np.savez(OUT / "pressaudit-local.npz", r=idx, old=p[idx], new=q[idx], stop=stop[idx])
    assert len(vectors) == 42
    signs = 2 * ((np.arange(2**16)[:, None] >> np.arange(16)) & 1) - 1
    z = np.array(list(vectors.values())).T
    null = np.abs(signs @ (z / np.linalg.norm(z, axis=0)))
    maxima = null.max(1)
    for j, (split, k) in enumerate(vectors):
        t = null[-1, j] - 1e-12
        allrows.append(
            dict(
                split=split,
                task="signs",
                scope="all",
                model=k,
                ref="candidate",
                n=len(dev),
                gain=z[:, j].sum(),
                raw=(null[:, j] >= t).mean(),
                family=(maxima >= t).mean(),
            )
        )
    df = pd.DataFrame(allrows)
    df.round(9).to_csv(OUT / "pressaudit.csv", index=False)
    print(
        df.query("model=='contrast' and (task=='signs' or (task=='review' and scope=='any'))")
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
