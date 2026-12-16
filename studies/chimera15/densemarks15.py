"""Compare subsecond flag histories against matched endpoint-only information."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from markshift15 import update
from stackmark15 import apply, inputs, offsets
from swing15 import DEST, partition, weights


def views(a):
    def total(v):
        return v.reshape(len(v), 2, 5, -1).sum(2).reshape(len(v), -1)

    mark = a[..., 4]
    end = mark[:, -1]
    last = mark[:, -2]
    lag = mark[:, -5]
    active = a[:, -1, :, 3] > 0
    group = active.reshape(-1, 2, 5)
    rank = group.cumsum(2) - 1
    order = np.argsort(~group, axis=2, kind="stable")
    lookup = np.take_along_axis(order, (rank + 1) % group.sum(2, keepdims=True).clip(min=1), 2)
    peer = np.take_along_axis(end.reshape(-1, 2, 5), np.where(group, lookup, np.arange(5)), 2).reshape(end.shape)
    np.testing.assert_array_equal(total(peer), total(end))
    data = {"now": total(end), "lag125": total(last), "lag250": total(mark[:, -3]), "lag500": total(lag)}
    data["sparse"] = total(mark[:, ::4].transpose(0, 2, 1))
    data["dense"] = total(mark.transpose(0, 2, 1))
    data["onset"] = total(np.stack([end * (1 - last), end * last, last * (1 - end)], 2))
    data["recent"] = total(np.stack([end, mark[:, -5:-1].mean(1), mark[:, :4].mean(1)], 2))
    data["missed"] = total(
        np.stack(
            [
                end,
                lag,
                mark[:, 0],
                mark[:, 1:4].max(1) * (1 - lag) * (1 - mark[:, 0]),
                mark[:, 5:8].max(1) * (1 - end) * (1 - lag),
            ],
            2,
        )
    )

    def action(x):
        step = np.linalg.norm(np.diff(x[..., :3], axis=1), axis=3)
        speed = step.sum(1) / 250
        turn = np.abs((np.diff(x[..., 8], axis=1) + 180) % 360 - 180).sum(1) / 180
        return np.stack([speed, turn], 2) * active[..., None]

    for tag, x in [("dense", a), ("sparse", a[:, ::4])]:
        move = action(x)
        for who, identity in [("own", end), ("peer", peer)]:
            data[tag + "_" + who] = np.column_stack([total(end), total(move * identity[:, :, None])])
    return data


def main():
    d, h, y, dev, m, x = inputs()
    n = len(dev)
    a = np.load(DEST / "dense_local.npy", mmap_mode="r")
    missing = np.load(DEST / "dense_missing.npy")
    assert a.shape == (len(d), 9, 10, 10)
    common = np.load(DEST / "observed_local.npy", mmap_mode="r")
    np.testing.assert_array_equal(a[:, ::4, :, 4:8], common[:, -3:])
    assert not missing[:, ::4].any()
    view = views(a)
    endpoint = np.load(DEST / "clockgate-teams-exact-mass.npy")
    win = m["candidate"]["win"][:, 1]
    w = weights(dev)
    complete = ~missing[:n].any((1, 2))
    visible = a[:n, :, :, 4].any(2)
    stable = ((h[:n, :, :, 5] > 0) == (h[:n, -1:, :, 5] > 0)).all((1, 2))
    audit = pd.DataFrame(
        [
            dict(
                windows=n,
                missing_frames=missing[:n].sum(),
                affected=(~complete).sum(),
                now=visible[:, -1].sum(),
                sparse=visible[:, ::4].any(1).sum(),
                dense=visible.any(1).sum(),
                missed=(visible.any(1) & ~visible[:, ::4].any(1)).sum(),
            )
        ]
    )
    print(audit.to_string(index=False), flush=True)
    audit.to_csv(DEST / "densemarks_audit.csv", index=False)
    folds = [partition(d, i) for i in range(8)]
    results = {"endpoint": {}, "winner": {}}
    for key, extra in view.items():
        shifts = offsets(d, x, y, extra, folds)
        for task, q in [("endpoint", apply(endpoint, shifts)), ("winner", update(win, shifts["win"], "win"))]:
            if task == "winner":
                loss = (q - dev.win.to_numpy()) ** 2
                prob = np.where(dev.win.to_numpy(), q, 1 - q)
            else:
                loss = ((q - np.eye(5)[y[:n]]) ** 2).sum(1)
                prob = q[np.arange(n), y[:n]]
            results[task][key] = (loss, np.log(prob.clip(min=1e-10)))
        print(key, flush=True)
    rows = []
    for task, models in results.items():
        for ctrl, key in [("now", k) for k in models if k != "now"] + [
            ("sparse", "dense"),
            ("dense_peer", "dense_own"),
            ("sparse_own", "dense_own"),
        ]:
            old, logold = models[ctrl]
            new, lognew = models[key]
            diff = old - new
            rows.append(
                dict(
                    task=task,
                    control=ctrl,
                    recipe=key,
                    reference=w @ old,
                    brier=w @ new,
                    log_gain=w @ (lognew - logold),
                    complete_gain=w @ (diff * complete),
                    stable_gain=w @ (diff * stable),
                    **interval(dev, w, diff),
                )
            )
    table = pd.DataFrame(rows)
    print(table.round(7).to_string(index=False))
    table.to_csv(DEST / "densemarks.csv", index=False)


if __name__ == "__main__":
    main()
