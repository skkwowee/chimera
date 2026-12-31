"""Matched projected trade controls and cross-fitted top-responder calibration. Development only."""

import numpy as np
import pandas as pd
from worldpreaim16 import fit
from worldreturnangle16 import OUT, joint, main, project


def top(p):
    pick = p[:, :10].argmax(1)
    return pick, p[np.arange(len(p)), pick]


def calibrate(z, u, i, truth, series, fold, ids, outer):
    out = np.full((len(truth), 2), np.nan)
    for f in np.unique(fold):
        te = fold == f
        tr = ~np.isin(series, series[te])
        edge = tr[u]
        remap = np.cumsum(tr) - 1
        inner = joint(z[edge], remap[u[edge]], i[edge], truth[tr], series[tr], ids[tr] % 3)
        p = np.zeros_like(outer)
        p[tr] = inner
        p[te] = outer[te]
        pick, prob = top(p)
        a = prob.clip(1e-7, 1 - 1e-7)
        loga = np.log(a)
        logb = np.log1p(-a)
        one = np.ones(len(truth))
        for j, x in enumerate([np.c_[one, loga - logb], np.c_[one, loga, logb]]):
            out[te, j] = fit(x, pick == truth, fold, series, masks=[(tr, te)])[te]
    assert np.isfinite(out).all()
    return out


def study(d, u, i, k, now, own, other, peer, designs, y, delay):
    n = len(y)
    row = np.arange(n)
    zero = np.zeros_like(own)
    src = np.stack([v for a in [-own, own, peer] for v in [a, zero, a]], 1)
    dst = np.stack([v for b in [other, -other, other] for v in [zero, b, b]], 1)
    grid = project(d, u, i, k, now, src, target=dst)
    models = dict(paths=designs["paths"])
    for j, name in enumerate(["reverse_responder", "reverse_killer", "peer"]):
        models[name] = np.c_[designs["corner"], grid[:, 3 * j : 3 * j + 3].reshape(len(u), -1)]
    series = d.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    count = np.bincount(ids)
    sample = np.random.default_rng(16).integers(len(count), size=(3000, len(count)))

    def interval(diff):
        sums = np.bincount(ids, weights=diff)
        return np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])

    rows = []
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
        for end in (64, 320):
            truth = np.where(delay <= end, y, 10)
            for name, z in models.items():
                p = joint(z, u, i, truth, series, fold)
                pick, prob = top(p)
                good = pick == truth
                loss = -np.log(p[row, truth])
                if name == "paths":
                    ref = loss
                    raw = (prob - good) ** 2
                    cal = calibrate(z, u, i, truth, series, fold, ids, p)
                low, high = interval(loss - ref)
                changed = np.unique(u[(z != models["paths"]).any(1)]).size
                variants = dict(raw=prob)
                if name == "paths":
                    variants.update(platt=cal[:, 0], beta=cal[:, 1])
                for method, conf in variants.items():
                    err = (conf - good) ** 2
                    lo, hi = interval(err - raw)
                    for volume in (0.05, 0.1, 0.2):
                        calls = []
                        for f in np.unique(fold):
                            pool = row[fold == f]
                            calls.extend(pool[np.argsort(-prob[pool], kind="stable")[: round(len(pool) * volume)]])
                        c = np.asarray(calls)
                        rows.append(
                            dict(
                                split=split,
                                end=end,
                                model=name,
                                method=method,
                                changed=changed,
                                loss=loss.mean(),
                                delta=(loss - ref).mean(),
                                low=low,
                                high=high,
                                top_brier=err.mean(),
                                brier_delta=(err - raw).mean(),
                                brier_low=lo,
                                brier_high=hi,
                                volume=volume,
                                calls=len(c),
                                correct=good[c].sum(),
                                half=(good[c] & (delay[c] >= 32)).sum(),
                                expected=conf[c].sum(),
                                wrong=(~good[c] & (truth[c] < 10)).sum(),
                                none=(truth[c] == 10).sum(),
                            )
                        )
            print(split, end, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "worldreturncal16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=study)
