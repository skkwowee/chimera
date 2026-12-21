"""Test the fixed exactspace pressure rule on every development benchmark round.

Add half of the held logit difference to the frozen full candidate or
retained forecast. Compare different sites, timing, rosters and carriers.
Both nested logistic models include clock and clock by live count. Neither
model sees the benchmark predictions or held residuals during training.
Postplant forecasts and exact endpoints are invariant. Positive gain
means lower Brier, using the original series/round/window weights.
"""

import numpy as np
import pandas as pd
from finalaudit16 import losses, metrics
from freezescore16 import composition
from gapfresh16 import rotate
from gaplift16 import references
from history16 import OUT, development, folds, load_forecasts
from order16 import weights
from routeeconomy16 import features
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression


def design(d, h):
    base, pre = features(d, h)
    x = h[:, -1]
    with np.load(OUT / "pressgrid-local.npz") as z:
        dist = z["dist"][:, :, -1]
        live = z["live"]
        c = z["carrier"]
    np.testing.assert_array_equal(pre, ~x[:, :, 13].any(1))
    np.testing.assert_array_equal(live, x[:, :, 5] > 0)
    count = live.reshape(len(d), 2, 5).sum(2)
    gear = (x[:, :, 7] * live).reshape(len(d), 2, 5).sum(2) / count.clip(min=1)
    equal = count[:, 0] == count[:, 1]
    phase = np.c_[
        equal & (gear.min(1) < 1500), equal & (gear.min(1) >= 4000), count[:, 0] > count[:, 1], d["round"].isin([1, 13])
    ]
    buy, weapon, _ = composition(np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[:, 0])
    sec = d.seconds.to_numpy()
    late = np.exp(-np.maximum(115 - sec, 0) / 30)
    state = np.c_[base["clock_linear"], phase, buy, weapon, late, late[:, None] * count, c.any(1), c.any(1) * late]
    r = np.arange(len(d))

    def masses(channel):
        p = np.exp(-dist[..., channel].astype(float) / 1200) * live[:, None]
        t, b = p[:, :, :5].sum(2), p[:, :, 5:].sum(2)
        site = t.argmax(1)
        return p, t, b, site

    p, t, b, s = masses(0)
    _, u, v, a = masses(1)
    lead = t[r, s]
    cover = b[r, s]
    delta = lead - cover
    simple = late * delta
    other = c[r[:, None], rotate(live)] & live
    np.testing.assert_array_equal(c.sum(1), other.sum(1))

    def bomb(which):
        near = (p * which[:, None]).sum(2)
        target = np.where(c.any(1), near.argmax(1), s)
        return np.c_[late * (t - b)[r, target], late * near.max(1), late * near[r, s]]

    # Follow-up after observing an inverse slope at the quieter site.
    # Subtract that site's advantage so the comparison depends on how
    # the two sides are distributed, not their aggregate proximity.
    spread = lead - t[r, 1 - s]
    response = cover - b[r, 1 - s]
    contrast = late * (spread - response)
    z = dict(
        contrast=contrast,
        reverse=late * (spread + response),
        spread=late * spread,
        response=late * response,
        continuous=contrast * np.tanh(2 * spread),
        share=late * (spread / count[:, 0].clip(min=1) - response / count[:, 1].clip(min=1)) * 4,
        separate=np.c_[late * spread, late * response],
        weighted=np.c_[simple, contrast],
        simple=simple,
        wrong=late * (lead - b[r, 1 - s]),
        opposite=late * (t - b)[r, 1 - s],
        lines=late * (u - v)[r, a],
        attacker=late * lead,
        defender=late * cover,
        unweighted=delta,
        early=(1 - late) * delta,
        split=np.c_[late * lead, late * cover],
        both=late * (t - b).sum(1),
        best=late * (t - b).max(1),
        carrier=np.c_[simple, bomb(c)],
        rotated=np.c_[simple, bomb(other)],
    )
    # Hold the penalty scale constant across timing and distance variants.
    return pre, state, {k: 3 * f.reshape(len(d), -1) for k, f in z.items()}


def estimate(d, pre, state, z, n, split):
    y = d.win.to_numpy()
    raw = {k: np.zeros(n) for k in ["base", *z]}
    used = np.zeros(n, bool)
    for f, name, tr, te in folds(d, split == "maps"):
        tr = tr[pre[tr]]
        te = te[pre[te]]
        if not len(te):
            continue
        assert not used[te].any() and not np.intersect1d(tr, te).size
        used[te] = True
        train, test = state[tr], state[te]
        for key in raw:
            a, b = (train, test) if key == "base" else (np.c_[train, z[key][tr]], np.c_[test, z[key][te]])
            fit = LogisticRegression(C=0.1, solver="newton-cholesky", tol=1e-6, max_iter=60).fit(a, y[tr])
            assert fit.n_iter_.max() < 60
            raw[key][te] = fit.decision_function(b)
        print(split, f, name, used.sum(), flush=True)
    np.testing.assert_array_equal(used, pre[:n])
    np.savez(OUT / f"presswin-{split}-local.npz", **raw)
    return raw


def assess(dev, split, raw):
    w = weights(dev)
    y = dev.win.to_numpy()
    series = pd.factorize(dev.series)[0]
    maps = pd.factorize(dev["map"])[0]
    draws = np.random.default_rng(1515).multinomial(16, np.full(16, 1 / 16), size=20000)
    rows = []
    for ref, p in references(split, y, w).items():
        bank = {}
        for k, z in raw.items():
            q = p.copy()
            use = (z != raw["base"]) & (p > 0) & (p < 1)
            q[use] = expit(logit(p[use]) + 0.5 * (z - raw["base"])[use])
            np.testing.assert_array_equal(p[~use], q[~use])
            bank[k] = q
        for key, q in bank.items():
            stats = metrics(w @ losses(q, y))
            controls = ["base"]
            if key not in ("base", "simple"):
                controls.append("simple")
            if key == "carrier":
                controls.append("rotated")
            if key in ("reverse", "spread", "response", "continuous", "share", "separate", "weighted"):
                controls.append("contrast")
            for control in controls:
                old = bank[control]
                delta = (old - y) ** 2 - (q - y) ** 2
                values = np.bincount(series, w * delta)
                permap = np.bincount(maps, w * delta)
                lo, hi = np.quantile(draws @ values, [0.025, 0.975])
                omit = ~np.isin(series, values.argsort()[-2:])
                rows.append(
                    dict(
                        split=split,
                        reference=ref,
                        model=key,
                        control=control,
                        n=len(dev),
                        brier=stats[0],
                        gain=w @ delta,
                        low=lo,
                        high=hi,
                        series_up=(values > 0).sum(),
                        maps_up=(permap > 0).sum(),
                        omit_two=np.average(delta[omit], weights=w[omit]),
                        omit_map_min=((w @ delta - permap) / (1 - np.bincount(maps, w))).min(),
                        logloss=stats[1],
                        ece=stats[2],
                        bias=stats[3],
                    )
                )
    return rows


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    np.testing.assert_array_equal(d.win[:n], dev.win)
    pre, state, z = design(d, h)
    assert pre[:n].sum() == 10704
    rows = []
    for split in ("maps", "teams"):
        raw = estimate(d, pre, state, z, n, split)
        rows.extend(assess(dev, split, raw))
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(OUT / "presswin.csv", index=False)
        print(df.query("reference=='candidate' and control=='base'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
