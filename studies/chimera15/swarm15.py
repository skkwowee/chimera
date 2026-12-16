"""Direct outcome models with event clocks and movement bursts."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from swing15 import DEST, load_forecasts, partition, round_weights


def features(h):
    live = h[..., 5] > 0
    age = (live[:, 1:] != live[:, :-1]).any(2)
    clock = np.column_stack([np.cumprod(~age[:, ::-1], 1).sum(1), np.cumprod(h[:, ::-1, 0, 13], 1).sum(1)])
    speed = np.linalg.norm(np.diff(h[:, -9:, :, :3], axis=1), axis=-1) * live[:, None, -1, :]
    pose = np.any(np.diff(h[:, -9:, :, 10:13], axis=1) != 0, axis=-1) * live[:, None, -1, :]

    def summary(v, p):
        total = v.reshape(-1, 8, 2, 5).sum(3)
        burst = np.abs(total[:, :, None] - total[:, None, :]).mean((1, 2)) / (total.mean(1) + 1)
        return np.column_stack(
            [
                burst,
                total[:, -1],
                total.std(1),
                p.reshape(-1, 8, 2, 5).sum(3).max(1),
                (p * v).reshape(-1, 8, 2, 5).sum((1, 3)),
            ]
        )

    order = np.random.default_rng(15).random(speed.shape).argsort(1)
    locked = order.copy()
    locked[:, :7] = order[:, :7].argsort(1)
    locked[:, 7] = 7
    assert (np.sort(locked, axis=1) == np.arange(8)[None, :, None]).all()
    return dict(
        clock=clock,
        locked=summary(np.take_along_axis(speed, locked, 1), np.take_along_axis(pose, locked, 1)),
        burst=summary(speed, pose),
        shuffle=summary(np.take_along_axis(speed, order, 1), np.take_along_axis(pose, order, 1)),
    )


def main():
    from features14 import development, make_blocks

    d, h, r, y = development()
    dev, t, _ = load_forecasts()
    np.testing.assert_array_equal(t, y[: len(dev)])
    blocks = make_blocks(d, h, r)
    x = np.column_stack([blocks[k] for k in ("state", "phase", "economy", "route", "pose")])
    z = features(h)
    for name, keys in dict(
        fixed=["clock", "locked"], static=[], clock=["clock"], dynamic=["clock", "burst"], shuffle=["clock", "shuffle"]
    ).items():
        a = np.column_stack([x] + [z[k] for k in keys])
        pred = np.full((len(dev), 5), np.nan)
        for fold in range(8):
            tr, te = partition(d, fold)
            wt = round_weights(d.iloc[tr])
            model = HistGradientBoostingClassifier(
                max_iter=75,
                max_leaf_nodes=10,
                learning_rate=0.07,
                l2_regularization=5,
                early_stopping=False,
                random_state=15,
            )
            model.fit(a[tr], y[tr], sample_weight=wt / wt.mean())
            pred[te] = model.predict_proba(a[te])
        assert np.isfinite(pred).all()
        np.save(DEST / f"swarm-{name}.npy", pred)
        print(name, flush=True)


if __name__ == "__main__":
    main()
