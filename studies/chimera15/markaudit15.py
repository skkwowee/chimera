"""Separate contemporaneous replay flags, lag, side identity and player assignment."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from markshift15 import fit_offsets, update
from swing15 import DEST, load_forecasts, partition, weights


def main():
    from features14 import development, make_blocks

    d, h, r, y = development()
    dev, labels, m = load_forecasts()
    n = len(dev)
    a = np.load(DEST / "observed_local.npy")
    age = np.load(DEST / "clock_local.npy")[:, 0]
    blocks = make_blocks(d, h, r)
    x = np.column_stack([blocks[k] for k in ("state", "phase", "route", "economy", "motion")] + [age])
    fixed = np.load(DEST / "clockgate-teams-exact-mass.npy")
    w = weights(dev)
    folds = [partition(d, i) for i in range(8)]
    now = a[:, -1, :, 0]

    def pool(v):
        return v.reshape(len(d), 2, 5, -1).sum(2).reshape(len(d), -1)

    active = h[:, -1, :, 5] > 0
    recent = np.linalg.norm(h[:, -1, :, :3] - h[:, -5, :, :3], axis=2) / 500
    features = np.stack([recent, r[:, -1, :, 2], h[:, -1, :, 5] / 100, a[:, -1, :, 1].clip(0, 5) / 5], 2)

    def identity(marker):
        return np.column_stack([pool(now), pool(features * marker[..., None])])

    group = active.reshape(len(d), 2, 5)
    rank = group.cumsum(2) - 1
    order = np.argsort(~group, axis=2, kind="stable")
    indices = np.take_along_axis(order, (rank + 1) % group.sum(2, keepdims=True).clip(min=1), 2)
    peer = np.take_along_axis(now.reshape(len(d), 2, 5), np.where(group, indices, np.arange(5)), 2).reshape(now.shape)
    np.testing.assert_array_equal(pool(peer), pool(now))
    views = {
        "current": pool(now),
        "halfsecond": pool(a[:, -2, :, 0]),
        "onset": pool(now * (1 - a[:, -2, :, 0])),
        "identity": identity(now),
        "rotated": identity(peer),
        "allflags": pool(a[:, -1]),
        "flash": pool(a[:, -1, :, 1]),
        "scope": pool(a[:, -1, :, 2]),
        "objective": pool(a[:, -1, :, 3]),
    }
    records = []
    for task, t in [
        ("change", np.where(y < 3, y != 1, -1)),
        ("direction", np.where(np.isin(y, [0, 2]), y == 2, -1)),
        ("win", d.win.to_numpy()),
    ]:
        shifts = {}
        for key, z in views.items():
            offset = np.full(n, np.nan)
            for train, test in folds:
                offset[test] = fit_offsets(d, x, z, t, train, test)
                if key == "current":
                    shifts.setdefault("side_swap", np.zeros(n))[test] = fit_offsets(
                        d, x, np.where(np.isin(np.arange(len(d)), test)[:, None], z[:, ::-1], z), t, train, test
                    )
            assert np.isfinite(offset).all()
            shifts[key] = offset
            if key == "current":
                random = np.random.default_rng(1515)
                shuffled = offset.copy()
                for ids in dev.groupby(["series", "map"]).indices.values():
                    shuffled[ids] = random.permutation(offset[ids])
                shifts["shuffled"] = shuffled
        if task == "change":
            changes = shifts
            continue
        for key, offset in shifts.items():
            if task == "win":
                base = m["candidate"]["win"][:, 1]
                pred = update(base, offset, "win")
                prob = np.stack([1 - pred, pred], 1)
                old = np.stack([1 - base, base], 1)
                label = dev.win.to_numpy().astype(int)
            else:
                old = fixed
                prob = update(update(old, changes[key], "change"), offset, "direction")
                label = labels
            np.testing.assert_allclose(prob.sum(1), 1, atol=1e-6)
            truth = np.eye(prob.shape[1])[label]
            loss = ((truth - prob) ** 2).sum(1)
            ref = ((truth - old) ** 2).sum(1)
            if task == "win":
                ref = ref / 2
                loss = loss / 2
            diff = ref - loss
            log_gain = w @ np.log((prob[np.arange(n), label] + 1e-10) / (old[np.arange(n), label] + 1e-10))
            by = pd.Series(w * diff).groupby(dev["map"].to_numpy()).sum()
            records.append(
                dict(
                    task="endpoint" if task == "direction" else task,
                    recipe=key,
                    reference=w @ ref,
                    brier=w @ loss,
                    log_gain=log_gain,
                    maps=(by > 0).sum(),
                    **interval(dev, w, diff),
                )
            )
        print(task, flush=True)
    table = pd.DataFrame(records)
    print(table.round(6).to_string(index=False))
    table.to_csv(DEST / "markaudit.csv", index=False)


if __name__ == "__main__":
    main()
