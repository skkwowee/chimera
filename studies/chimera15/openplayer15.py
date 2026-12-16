"""Give each player a location relative to that side's previous opening trajectories."""

import sys

import numpy as np
import torch
from cuememory15 import FRESH, SEEDS, Memory, main, objective
from swing15 import DEST

MODES = ("aligned", "peer", "reverse", "pooled", "zero")


def build(d, h, reverse=False):
    pos = h[..., :3].reshape(len(d), 17, 2, 5, 3) / 1500
    live = (h[..., 5] > 0).reshape(len(d), 17, 2, 5)
    rounds = d["round"].to_numpy()
    seconds = d.seconds.to_numpy()
    result = np.zeros((len(d), 17, 2, 5, 8), np.float32)
    for ix in d.groupby(["series", "demo", (d["round"] - 1) // 12]).indices.values():
        if rounds[ix[0]] > 24:
            continue
        prior = []
        for k in sorted(set(rounds[ix])):
            rows = ix[rounds[ix] == k]
            if prior:
                assert (rounds[prior] < k).all()
                openings = pos[prior]
                mask = live[prior]
                if reverse:
                    openings = openings[:, ::-1]
                    mask = mask[:, ::-1]
                for group in np.array_split(rows, (len(rows) + 31) // 32):
                    delta = pos[group, None, :, :, :, None] - openings[None, :, :, :, None, :, :]
                    dist = np.linalg.norm(delta, axis=-1)
                    use = mask[None, :, :, :, None, :]
                    avg = (dist * use).sum(5) / use.sum(5)
                    near = np.where(use, dist, np.inf).min(5)
                    far = (dist * use).max(5)
                    result[group] = np.stack(
                        [
                            avg.mean(1),
                            near.mean(1),
                            far.mean(1),
                            avg.std(1),
                            avg[:, -1],
                            near[:, -1],
                            far[:, -1],
                            np.ones_like(avg[:, -1]),
                        ],
                        axis=-1,
                    )
            prior.append(rows[np.argmin(seconds[rows])])
    assert np.isfinite(result).all()
    return (result * live[..., None]).reshape(len(d), 17, 10, 8)


def alter(a, h, mode):
    if mode == "zero":
        return np.zeros_like(a)
    grouped = a.reshape(len(a), 17, 2, 5, 8)
    live = (h[..., 5] > 0).reshape(len(a), 17, 2, 5)
    if mode == "pooled":
        mean = grouped.sum(3, keepdims=True) / live.sum(3, keepdims=True)[..., None].clip(min=1)
        out = (mean * live[..., None]).astype(np.float32)
    elif mode == "peer":
        rank = live.cumsum(3) - 1
        order = np.argsort(~live, axis=3, kind="stable")
        idx = np.take_along_axis(order, (rank + 1) % live.sum(3, keepdims=True).clip(min=1), 3)
        out = np.take_along_axis(grouped, np.where(live, idx, np.arange(5))[..., None], axis=3)
    else:
        return a
    np.testing.assert_allclose(out.sum(3), grouped.sum(3), atol=2e-5)
    return out.reshape(a.shape)


def prepare():
    from features14 import development

    d, h, _, _ = development()
    order = [1, 0, 3, 2, 4, 6, 8, 9, 7, 5]
    ix = np.flatnonzero(d["round"].to_numpy() <= 3)[::-1]
    for mode in ("aligned", "reverse"):
        a = build(d, h, mode == "reverse")
        b = build(d.iloc[ix], h[ix][:, :, order], mode == "reverse")
        np.testing.assert_allclose(b, a[ix][:, :, order], atol=2e-6)
        assert not a[d["round"].isin([1, 13]).to_numpy()].any()
        for key in ("peer", "pooled"):
            alter(b, h[ix][:, :, order], key)
        np.save(DEST / f"openplayer-local-{mode}.npy", a)
        print(mode, "prefix and ordering checks passed", flush=True)


def train(transfer):
    from features14 import development

    d, h, _, _ = development()

    def transform(inputs, mode):
        c, x, alive = inputs
        key = "reverse" if mode == "reverse" else "aligned"
        a = np.load(DEST / f"openplayer-local-{key}.npy")
        assert a.shape == (len(d), 17, 10, 8)
        v = alter(a, h, mode)
        return c, torch.cat([x, torch.tensor(v, device=x.device)], -1), alive

    main(
        "openplayermaps" if transfer else "openplayer",
        MODES,
        (*SEEDS, *FRESH),
        extra=objective,
        map_transform=transform,
        exclude_maps=transfer,
        factory=Memory,
    )


if __name__ == "__main__":
    if "--prepare" in sys.argv:
        prepare()
    else:
        train("--maps" in sys.argv)
