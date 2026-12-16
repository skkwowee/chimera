"""Signed areas of paired behavior channels from the past four seconds."""

import numpy as np
import pandas as pd
from candidate15 import construct
from checkhundred15 import blend
from sixscene15 import update
from sklearn.linear_model import LogisticRegression
from swing15 import DEST, load_forecasts, partition, round_weights, weights


def areas(v):
    left = v.cumsum(1) - v
    i, j = np.triu_indices(v.shape[-1], 1)
    return (left[..., i] * v[..., j] - left[..., j] * v[..., i]).sum(1)


def check():
    v = np.array([[[1.0, 0], [0, 1]]])
    np.testing.assert_allclose(areas(v), 1)
    np.testing.assert_allclose(areas(v[:, ::-1]), -1)
    np.testing.assert_allclose(areas(v + 0), areas(np.repeat(v * 0.5, 2, 1)))


def make(h, r):
    past = h[:, -9:].astype(float)
    live = (past[:, -1, :, 5] > 0).reshape(-1, 2, 5)
    active = past[:, :-1, :, 5] > 0
    speed = np.linalg.norm(np.diff(past[..., :3], axis=1), axis=3) / 125
    turn = np.abs((np.diff(past[..., 3], axis=1) + 180) % 360 - 180) / 180
    decline = (-np.diff(past[..., 5], axis=1) / 100).clip(0, 1)
    gap = np.diff(r[:, -9:, :, 2], axis=1)
    individual = np.stack([speed.clip(max=2), turn, decline, gap], 3) * active[..., None]
    individual = individual.reshape(len(h), 8, 2, 5, 4)
    team = individual.sum(3, keepdims=True)
    others = (team - individual) / 4
    opponent = np.broadcast_to(team[:, :, ::-1] / 5, others.shape)
    v = np.concatenate([individual, others[..., ::2], opponent[..., ::2]], -1)

    def pool(a):
        a = a.reshape(len(h), 2, 5, -1)
        mask = live[..., None]
        mean = (a * mask).sum(2) / mask.sum(2).clip(min=1)
        return np.concatenate([mean, np.where(mask, a, -np.inf).max(2)], 2).reshape(len(h), -1)

    order = np.random.default_rng(15).random((len(v), 8)).argsort(1)
    shuffled = np.take_along_axis(v, order[:, :, None, None, None], 1)
    np.testing.assert_allclose(shuffled.sum(1), v.sum(1), atol=1e-8)
    aligned = areas(v)
    np.testing.assert_allclose(areas(v[:, ::-1]), -aligned, atol=1e-8)
    return pool(v.sum(1)), pool(aligned), pool(areas(shuffled))


def main():
    from features14 import development, make_blocks

    d, h, r, y = development()
    dev, truth, m = load_forecasts()
    np.testing.assert_array_equal(y[: len(dev)], truth)
    base = update(construct(m["candidate"])["both"], np.load(DEST / "refitfine-partial.npy")[:, :, [0, 2]].sum(2))
    blocks = make_blocks(d, h, r)
    x = np.column_stack([blocks[k] for k in ("state", "phase", "route", "economy")])
    totals, aligned, shuffled = make(h, r)
    full = (h[: len(dev), -1, :, 5] > 0).all(1)
    folds = [partition(d, i) for i in range(8)]
    rows = []
    for task, label in [
        ("direction", np.where(np.isin(y, [0, 2]), y == 2, -1)),
        ("change", np.where(y < 3, y != 1, -1)),
    ]:
        preds = {"selected": base}
        for key, parts in [
            ("base", []),
            ("totals", [totals]),
            ("aligned", [totals, aligned]),
            ("shuffled", [totals, shuffled]),
        ]:
            a = np.column_stack([x, *parts])
            assert np.isfinite(a).all()
            pred = np.full((len(dev), 2), np.nan)
            for train, test in folds:
                tr = train[label[train] >= 0]
                mean = a[tr].mean(0)
                scale = a[tr].std(0).clip(min=0.0001)
                z = ((a - mean) / scale).clip(-5, 5)
                wt = round_weights(d.iloc[tr])
                clf = LogisticRegression(C=0.005, max_iter=300)
                clf.fit(z[tr], label[tr], sample_weight=wt / wt.mean())
                pred[test] = clf.predict_proba(z[test])
            preds[key] = blend(base, pred, task)
        for group, mask in [("all", np.ones(len(dev), bool)), ("ten", full)]:
            w = weights(dev[mask])
            loss = {k: ((p[mask] - np.eye(5)[truth[mask]]) ** 2).sum(1) for k, p in preds.items()}
            for ctrl, key in [("selected", k) for k in preds if k != "selected"] + [
                ("totals", "aligned"),
                ("shuffled", "aligned"),
            ]:
                by = pd.Series(w * (loss[ctrl] - loss[key])).groupby(dev.series.to_numpy()[mask]).sum().to_numpy()
                assert len(by) == 16
                lo, hi = np.quantile(np.random.default_rng(1515).choice(by, (20000, 16)).sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        group=group,
                        task=task,
                        control=ctrl,
                        recipe=key,
                        reference=w @ loss[ctrl],
                        brier=w @ loss[key],
                        gain=by.sum(),
                        lower=lo,
                        upper=hi,
                        improved=(by > 0).sum(),
                    )
                )
    table = pd.DataFrame(rows)
    print(table.query("recipe=='aligned'").round(6).to_string(index=False))
    table.to_csv(DEST / "signature.csv", index=False)


if __name__ == "__main__":
    check()
    main()
