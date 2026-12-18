"""Hold second loss side and delay fixed when splitting off a repeat killer."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from replyrisk16 import I, inputs, targets
from scipy.special import expit
from sklearn.linear_model import LogisticRegression


def fit(x, y):
    return LogisticRegression(C=0.25, max_iter=400).fit(x, y)


def fan(h):
    from firstrike16 import J, angles

    state = h[:, -1]
    dist, aim = angles(state)
    live = state[..., 5] > 0
    view = np.load(OUT / "pastview-local.npz")["possible"][:, -1]
    near = np.exp(-dist / 700)
    fields = []
    for a, b in zip(I, J, strict=True):
        ids = np.arange(10)
        others = ids[(ids // 5 == b // 5) & (ids != b)]
        mates = ids[(ids // 5 == a // 5) & (ids != a)]
        active = live[:, others]
        diff = state[:, others, :3] - state[:, a, None, :3]
        target = state[:, b, :3] - state[:, a, :3]
        cosine = (diff * target[:, None]).sum(2) / (dist[:, a, others] * dist[:, a, b, None]).clip(min=1)
        narrow = np.exp(8 * (cosine.clip(-1, 1) - 1))
        support = live[:, mates, None] & active[:, None, :]
        fields.append(
            np.stack(
                [
                    (z * active).max(1)
                    for z in (
                        narrow * near[:, a, others],
                        (1 - narrow) * view[:, others, a],
                        near[:, b, others],
                        view[:, a, others] * narrow,
                        aim[:, a, others] * near[:, a, others],
                    )
                ]
                + [(z[:, mates[:, None], others] * support).max((1, 2)) for z in (near, near * aim, view)],
                1,
            )
        )
    return np.stack(fields, 1)


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    y = d.win.to_numpy(float)
    valid, possible, base, extra, rotate = inputs(d, h)
    r, e, label = targets(valid)
    same = np.isin(label, [3, 6])
    outcomes = np.load(OUT / "outcomes-local.npz")
    t = outcomes["when"][r]
    second = np.where(t > 0, t, 999).argsort(1)[:, 1]
    who = outcomes["who"][r, second]
    repeat = same & (who == I[e])
    target = np.where(repeat, 7 + (label == 6), label)
    side = (I < 5).astype(int)
    state = base[:, 0, 18:]
    sel = r < n
    rows = []
    models = {"pooled": [0, 1, 1, 2, 1, 1, 2, 2, 2], "timed": [0, 1, 2, 3, 4, 5, 6, 3, 6], "repeat": list(range(9))}
    x = np.dstack([base, extra])
    peer = np.take_along_axis(extra, rotate[..., None], 1)
    spread = fan(h)
    shuffled = np.take_along_axis(spread, rotate[..., None], 1)
    for split in ("teams", "maps"):
        data = np.load(OUT / f"fallcredit-{split}-local.npz")
        pred = data["pred"]
        delta = (data["joint"] - data["uniform"]).reshape(n, 50)
        modes = ["direct", "support", "rotated", "fan", "fan_rotated", "angles", "competition", "distance_only"]
        adj = {k: np.full(n, np.nan) for k in ["pooled", "timed", *modes]}
        oracle = {k: np.full(len(r), np.nan) for k in models}
        branch = {k: np.full(len(r), np.nan) for k in modes}
        for _, _, tr, te in folds(d, split == "maps"):
            train = np.isin(r, tr)
            test = np.isin(r, te)
            assert not (train & test).any()
            risk = fit(x[r[train], e[train]], label[train])
            q = risk.predict_proba(x[te].reshape(-1, x.shape[-1])).reshape(-1, 50, 7) * possible[te]
            q /= q.sum(2, keepdims=True)
            for key, groups in models.items():
                g = np.array(groups)
                size = g.max() + 1
                code = side[e] * size + g[target]
                design = np.column_stack([state[r], np.eye(2 * size)[code]])
                value = fit(design[train], y[r[train]])
                oracle[key][test] = value.predict_proba(design[test])[:, 1]
                b = value.coef_[0]
                offset = b[state.shape[1] :][side[:, None] * size + g]
                v = expit((state[te] @ b[: state.shape[1]] + value.intercept_[0])[:, None, None] + offset)
                if key != "repeat":
                    adj[key][te] = (delta[te] * (q * v[:, :, :7]).sum(2)).sum(1)
            for mode, z in zip(
                modes,
                [
                    base,
                    x,
                    np.dstack([base, peer]),
                    np.dstack([x, spread]),
                    np.dstack([x, shuffled]),
                    np.dstack([x, spread[..., :5]]),
                    np.dstack([x, spread[..., 5:]]),
                    np.dstack([x, spread[..., [2, 5]]]),
                ],
                strict=True,
            ):
                use = train & same
                classifier = fit(np.column_stack([z[r[use], e[use]], label[use] == 6]), repeat[use])
                coef = classifier.coef_[0]
                logits = z[te] @ coef[:-1] + classifier.intercept_[0]
                p = expit(logits[:, :, None] + coef[-1] * np.arange(2))
                local = np.flatnonzero(test & same)
                pos = np.searchsorted(te, r[local])
                np.testing.assert_array_equal(te[pos], r[local])
                branch[mode][local] = p[pos, e[local], (label[local] == 6).astype(int)]
                move = q[:, :, [3, 6]] * p
                refined = np.concatenate([q, move], 2)
                refined[:, :, [3, 6]] -= move
                np.testing.assert_allclose(refined.sum(2), 1)
                np.testing.assert_allclose(refined[:, :, [3, 6]] + move, q[:, :, [3, 6]])
                adj[mode][te] = (delta[te] * (refined * v).sum(2)).sum(1)
        for key, a in adj.items():
            # Add only the change from pooled sequence valuation to the incumbent.
            forecast = np.clip(pred + (a - adj["pooled"]), 0, 1)
            assert np.isfinite(forecast).all()
            test = same & sel
            brier = np.mean((branch[key][test] - repeat[test]) ** 2) if key in branch else np.nan
            p = oracle["repeat" if key in branch else key][sel]
            rows.append(
                dict(
                    split=split,
                    mode=key,
                    repeat_cases=repeat[sel].sum(),
                    same_losses=test.sum(),
                    branch_brier=brier,
                    oracle_brier=np.mean((p - y[r[sel]]) ** 2),
                    mean_shift=w @ abs(pred - forecast),
                    **score(forecast, y[:n], w),
                    **interval(dev, w, (pred - y[:n]) ** 2 - (forecast - y[:n]) ** 2),
                )
            )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "repeatvalue.csv", index=False)


if __name__ == "__main__":
    main()
