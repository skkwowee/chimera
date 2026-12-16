"""Measure changes in how the five players on each side distribute proximity across the other five."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from densemarks15 import views
from markshift15 import update
from openingref15 import predict
from quietgate15 import gate
from repeatimpact15 import references
from scipy.special import softmax
from stackmark15 import inputs
from swing15 import DEST, weights


def balance(p):
    dist = np.linalg.norm(p[:, :, :5, None] - p[:, :, None, 5:], axis=-1)

    def side(cost):
        prob = softmax(-cost / 0.4, axis=-1)
        mass = prob.sum(-2)
        return np.stack([mass.max(-1), mass.min(-1), mass.std(-1), prob.max(-1).mean(-1)], -1)

    return np.concatenate([side(dist), side(dist.swapaxes(-1, -2))], axis=-1)


def path(d, h):
    keys = ["series", "demo", "round", "seconds"]
    index = d.set_index(keys).index
    prev = index.get_indexer(d.assign(seconds=d.seconds - 5).set_index(keys).index)
    ix = np.flatnonzero(prev >= 0)
    np.testing.assert_array_equal(h[prev[ix], -1], h[ix, 6])
    usable = (h[:, -1, :, 5] > 0).all(1) & (prev >= 0)
    pos = h[:, -1, :, :3].astype(float) / 1000
    now = balance(pos[:, None])[:, 0]
    np.testing.assert_allclose(now, balance(pos[:, None, [2, 0, 1, 4, 3, 9, 7, 6, 8, 5]])[:, 0], atol=1e-9)
    old = np.zeros_like(now)
    spread = np.zeros_like(now)
    length = np.zeros(len(d))
    for i in np.argsort(d.seconds.to_numpy()):
        j = prev[i]
        if j < 0:
            continue
        length[i] = length[j] + 1
        old[i] = old[j] + (now[j] - old[j]) / length[i]
        spread[i] = spread[j] + (now[j] - old[i]) * (now[j] - old[j])
    std = np.sqrt((spread / length.clip(min=1)[:, None]).clip(min=0))
    recent = now - now[prev]
    return (
        usable,
        now,
        length,
        dict(
            recent=recent,
            history=now - old,
            variation=std,
            full=np.c_[now - old, std],
            t=(now - old)[:, :4],
            ct=(now - old)[:, 4:],
        ),
    )


def main():
    d, h, y, dev, m, x = inputs()
    n = len(dev)
    ref = references(d, h, y, dev, m, x)
    usable, now, length, blocks = path(d, h)
    print(usable[:n].sum(), flush=True)
    state = np.c_[x, now, length, views(np.load(DEST / "dense_local.npy", mmap_mode="r"))["recent"]]
    quiet = gate(h[:n], np.load(DEST / "observed_local.npy", mmap_mode="r")[:n])
    w = weights(dev)
    rows = []
    for split in ("teams", "maps"):
        for task, t in (
            ("change", np.where(y < 3, y != 1, -1)),
            ("direction", np.where(np.isin(y, [0, 2]), y == 2, -1)),
            ("win", d.win.to_numpy()),
        ):
            shifts = predict(d, state, blocks, usable, t, n, split)
            models = {"candidate": m["candidate"]["win"][:, 1]} if task == "win" else ref
            truth = t[:n] if task == "win" else np.eye(5)[y[:n]]
            for block, q in models.items():
                losses = {"base": ((q - truth) ** 2).reshape(n, -1).sum(1)}
                for key, delta in shifts.items():
                    p = update(q, delta, task)
                    losses[key] = ((p - truth) ** 2).reshape(n, -1).sum(1)
                for ctrl, key in [("base", key) for key in blocks] + [("recent", "history"), ("recent", "full")]:
                    diff = losses[ctrl] - losses[key]
                    by = pd.Series(w * diff).groupby(dev["map"].to_numpy()).sum()
                    rows.append(
                        dict(
                            split=split,
                            task=task,
                            block=block,
                            control=ctrl,
                            recipe=key,
                            reference=w @ losses[ctrl],
                            brier=w @ losses[key],
                            quiet=w @ (quiet * diff),
                            maps=(by > 0).sum(),
                            **interval(dev, w, diff),
                        )
                    )
            print(split, task, flush=True)
    table = pd.DataFrame(rows)
    print(table.round(7).to_string(index=False))
    table.to_csv(DEST / "balancepath.csv", index=False)


if __name__ == "__main__":
    main()
