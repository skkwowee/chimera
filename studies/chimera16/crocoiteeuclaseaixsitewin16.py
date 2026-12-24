"""Postplant bomb proximity and estimated coverage of approaching CTs."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixfit16 import data, folds
from crocoiteeuclaseaixtunedwin16 import grid
from crocoiteeuclasequiverscore16 import OUT, compare, store


def objective(a, i, pose, alive, base):
    with np.load(store("ray")) as ray:
        clear = ray["wall0"][i] & ~ray["smoke0"][i]
        focus = np.exp(-ray["angle0"][i] / 15) * np.exp(-ray["flash0"][i, :, None])
    bomb = a["bomb"][i, None]
    distance = np.linalg.norm(pose[:, -1, :, 2:5] - bomb, axis=2)
    advance = (np.linalg.norm(pose[:, -3, :, 2:5] - bomb, axis=2) - distance) / 64
    assert np.isfinite(distance).all()
    idx = np.broadcast_to(np.arange(10), alive.shape).copy()
    shuffled = idx.copy()
    rng = np.random.default_rng(815)
    for row, live in zip(shuffled, alive, strict=True):
        row[live] = rng.permutation(row[live])

    def build(order):
        j = np.arange(len(i))[:, None]
        near = np.exp(-distance[j, order] / 600) * alive
        move = advance[j, order] * near
        ct = near[:, 5:]
        ts = near[:, :5]
        dist = np.c_[base, ct.max(1), ts.max(1), ct.sum(1), ts.sum(1)]

        def gather(z):
            return z[j[:, :, None], order[:, :5, None], order[:, None, 5:]]

        sight = gather(clear) * alive[:, :5, None] * alive[:, None, 5:]
        pressure = (sight * gather(focus)).max(1)
        reverse = (sight * gather(focus.transpose(0, 2, 1))).max(1)
        roles = np.c_[
            dist,
            move[:, 5:].sum(1),
            move[:, :5].sum(1),
            (ct * pressure).max(1),
            (ct * (1 - pressure)).max(1),
            (ct * reverse).max(1),
            (ct * (sight.sum(1) >= 2)).max(1),
        ]
        age = a["now"][i] / 640
        gap = ct.max(1) - ts.max(1)
        clock = np.c_[base, gap, gap * age]
        return dist, roles, clock

    dist, roles, clock = build(idx)
    fake, wrong, control = build(shuffled)
    return dict(distance=dist, coverage=roles, shuffle=wrong, fake_distance=fake, clock=clock, control=control)


def test(a, b, d, src, n, lag, rows, stats, custom=None, outcome=None, smoothing=0):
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
    if custom is None:
        designs = objective(a, i, pose, alive, base)
    else:
        designs, tests = custom(d.iloc[r], a, i, pose, alive, base)
    endpoint, y = ("round", d.win.to_numpy()[r].astype(float)) if outcome is None else outcome(a, i, r)
    fit_y = (1 - smoothing) * y + smoothing * 0.5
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
            p = grid(z, fit_y, mask.reshape(-1, len(j)), np.repeat(pen, 5, axis=0)).reshape(mask.shape)
            score = (((p[:, 1 + inner, j] - y) ** 2) * train).sum(1) / train.sum(1)
            return score, p[:, 0]

        f = np.arange(len(train))
        score, p = map(np.stack, zip(*(evaluate(base, np.full((len(f), 7), level)) for level in levels), strict=True))
        best = score.argmin(0)
        state = p[best, f]
        forecasts = dict(tuned=state, fixed=p[2], original=p[-1])
        choices = dict(tuned=levels[best])
        for name, z in designs.items():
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
        pairs = [
            ("distance", "tuned"),
            ("distance", "fake_distance"),
            ("coverage", "tuned"),
            ("coverage", "distance"),
            ("coverage", "shuffle"),
            ("clock", "tuned"),
            ("clock", "control"),
            ("clock", "distance"),
        ]
        compare(
            rows, d, r, r >= 0, lag, "first", k[:-1], losses, pairs if custom is None else tests, [endpoint, "logloss"]
        )
        print(lag, k, flush=True)


if __name__ == "__main__":
    b, d, src, n, _ = data()
    rows, stats = [], []
    with np.load(store("land")) as a:
        for lag in (0, 16):
            test(a, b, d, src, n, lag, rows, stats)
    for name, values in [("sitewin", rows), ("sitewinstats", stats)]:
        pd.DataFrame(values).to_csv(OUT / ("crocoiteeuclaseaix" + name + ".csv"), index=False, float_format="%.10f")
