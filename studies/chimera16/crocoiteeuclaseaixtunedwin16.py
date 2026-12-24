"""Nested penalty selection with separate shrinkage for actor covariates."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixfit16 import data, folds
from crocoiteeuclasecalicofit16 import fit, gpu
from crocoiteeuclasequiverscore16 import OUT, compare, store
from scipy.special import expit


def grid(z, y, masks, pen):
    x = np.c_[np.ones(len(y)), z]
    out = []
    for start in range(0, len(masks), 64):
        ids = slice(start, start + 64)
        w = fit(x, y, np.arange(len(y)), masks[ids].astype(float), True, pen=gpu(pen[ids]))
        out.append(expit(w @ x.T))
    return np.vstack(out)


def test(a, b, d, src, n, lag, rows, stats):
    keep = np.flatnonzero((a["lag"] == lag) & np.isin(a["r"], n["r"]))
    keep = keep[np.argsort(a["tick"][keep], kind="stable")]
    r, idx = np.unique(a["r"][keep], return_index=True)
    i = keep[idx]
    lookup = dict(zip(n["r"], src, strict=True))
    _, idx, inv = np.unique(n["r"], return_index=True, return_inverse=True)
    for _, m, f in folds(b, src):
        assert (f[idx[inv]] == f).all() and (m[:, idx[inv]] == m).all()
    j = np.arange(len(i))
    pose = a["pose"][i].astype(float)
    hp = pose[:, -1, :, 0].clip(0) / 100
    alive = hp > 0
    g, v = a["g"][i], a["v"][i]
    assert (alive[j, g] & alive[j, v]).all()

    def count(x):
        return x.reshape(len(i), 2, 5).sum(2)

    base = np.c_[count(alive), count(hp), a["now"][i] / 640, g // 5]
    cue = a["cues"][i].sum(1)
    speed = np.linalg.norm(pose[:, -1, :, 2:5] - pose[:, -2, :, 2:5], axis=2) / 32

    def actor(s):
        mate = (np.arange(10) // 5 == s[:, None] // 5) & alive & (np.arange(10) != s[:, None])
        dist = np.linalg.norm(pose[:, -1, :, 2:5] - pose[j, -1, s, None, 2:5], axis=2)
        return np.c_[hp[j, s], speed[j, s], cue[j, s], (mate * np.exp(-dist / 800)).sum(1)]

    def swap(s):
        alt = s.copy()
        for step in range(4, 0, -1):
            other = s // 5 * 5 + (s + step) % 5
            alt = np.where(alive[j, other], other, alt)
        return alt

    def design(p, q):
        dist = np.linalg.norm(pose[j, -1, p, 2:5] - pose[j, -1, q, 2:5], axis=1)
        return np.c_[base, actor(p), actor(q), np.log1p(dist)]

    real = design(g, v)
    fake = design(swap(g), swap(v))
    y = d.win.to_numpy()[r].astype(float)
    series = np.unique(d.series.to_numpy()[r], return_inverse=True)[1]
    inner = np.random.default_rng(981).permutation(series.max() + 1)[series] % 4
    levels = np.array([0.25, 1, 2, 5, 20])
    for k, tr, te in folds(b, np.array([lookup[x] for x in r])):
        assert not tr[te, j].any()
        train = tr[np.unique(te)]
        fold = np.searchsorted(np.unique(te), te)
        mask = np.stack([train] + [train & (inner != s) for s in range(4)], 1)
        assert not mask[:, 1 + inner, j].any()

        def evaluate(z, pen, mask=mask, train=train):
            p = grid(z, y, mask.reshape(-1, len(j)), np.repeat(pen, 5, axis=0)).reshape(mask.shape)
            score = (((p[:, 1 + inner, j] - y) ** 2) * train).sum(1) / train.sum(1)
            return score, p[:, 0]

        f = np.arange(len(train))
        score, p = map(np.stack, zip(*(evaluate(base, np.full((len(f), 7), level)) for level in levels), strict=True))
        best = score.argmin(0)
        state = p[best, f]
        forecasts = dict(tuned=state, fixed=p[2], original=p[-1])
        choices = dict(tuned=levels[best])
        for name, z in [("actor", real), ("swap", fake)]:
            trials = [(score[best, f], state)]
            for strength in [5, 25, 125]:
                penalties = np.full((len(f), z.shape[1] + 1), float(strength))
                penalties[:, :7] = levels[best, None]
                trials.append(evaluate(z, penalties))
            errs, probs = map(np.stack, zip(*trials, strict=True))
            which = errs.argmin(0)
            forecasts[name] = probs[which, f]
            choices[name] = np.array([0, 5, 25, 125])[which]
        losses = {}
        for name, prob in forecasts.items():
            q = prob[fold, j].clip(1e-7, 1 - 1e-7)
            assert np.isfinite(q).all()
            losses[name] = np.c_[(q - y) ** 2, -np.log(np.where(y, q, 1 - q))]
            bins = np.minimum(9, (10 * q).astype(int))
            ece = np.abs(np.bincount(bins, q - y)).sum() / len(j)
            selected = choices.get(name, np.full(len(f), -1))[fold]
            stats.append(
                dict(
                    lag=lag,
                    split=k[:-1],
                    model=name,
                    n=len(j),
                    mean=q.mean(),
                    observed=y.mean(),
                    ece10=ece,
                    **{"pen_" + str(l): int((selected == l).sum()) for l in [0, 0.25, 1, 2, 5, 20, 25, 125]},
                )
            )
        pairs = [("tuned", "original"), ("tuned", "fixed"), ("actor", "tuned"), ("actor", "swap"), ("swap", "tuned")]
        compare(rows, d, r, r >= 0, lag, "first", k[:-1], losses, pairs, ["round", "logloss"])
        print(lag, k, flush=True)


if __name__ == "__main__":
    b, d, src, n, _ = data()
    rows, stats = [], []
    with np.load(store("land")) as a:
        for lag in (0, 16):
            test(a, b, d, src, n, lag, rows, stats)
    for name, values in [("tunedwin", rows), ("tunedwinstats", stats)]:
        pd.DataFrame(values).to_csv(OUT / ("crocoiteeuclaseaix" + name + ".csv"), index=False, float_format="%.10f")
