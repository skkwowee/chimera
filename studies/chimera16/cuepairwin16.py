"""Do specific responses to earlier enemy cues change round forecasts?"""

import numpy as np
import pandas as pd
from forkmix16 import fit
from history16 import OUT, development, folds, load_forecasts
from order16 import context, interval, score, weights
from social16 import peer_index


def design(d, h):
    _, state, _ = context(d, h)
    live = h[:, -2, :, 5] > 0
    peer = peer_index(live)
    fire = np.load(OUT / "fireclock-local.npz")["counts"]
    step = np.load(OUT / "demosound-local.npz")["events"][:, -2, :, 1]
    view = np.load(OUT / "pastview-local.npz")["possible"][:, -3:-1].any(1)
    xyz = h[:, -5:, :, :3]
    i, j = np.where(np.arange(10)[:, None] // 5 != np.arange(10) // 5)
    r = np.arange(len(h))[:, None]
    v = xyz[:, -2, j] - xyz[:, -2, i]
    dist = np.linalg.norm(v, axis=2)
    unit = v / dist.clip(min=1)[..., None]
    mask = live[:, i] & live[:, j] & (h[:, -1, i, 5] > 0) & ~view[:, i, j]
    loc = xyz[:, -2, i] + (xyz[:, -3, i] - xyz[:, -2, i]) * step[:, j, 1:2] / 32
    reach = (step[:, j, 0] > 0) & (np.linalg.norm(loc - step[:, j, 3:], axis=2) <= step[:, j, 2])
    w = mask * np.exp(-dist / 1100)
    signals = [w * reach, w * (fire[:, 2, j] > 0)]

    def response(t):
        def aim(k):
            y, p = np.deg2rad(h[:, k, :, 3:5]).transpose(2, 0, 1)
            return np.stack([np.cos(y) * np.cos(p), np.sin(y) * np.cos(p), -np.sin(p)], -1)

        delta = aim(t) - aim(t - 1)
        move = (xyz[:, t] - xyz[:, t - 1]) / 125
        speed = np.linalg.norm(move, axis=2)
        return [
            np.sum(delta[:, i] * unit, axis=2),
            np.sum(move[:, i] * unit, axis=2).clip(-1, 1),
            (speed[:, i] < 0.15).astype(float),
            (fire[:, t, i] > 0).astype(float),
        ]

    now, prior = response(-1), response(-3)

    def side(z):
        return z.reshape(-1, 2, 25).sum(2)

    def stack(xs):
        return np.column_stack([side(x) for x in xs])

    base = np.c_[state, stack([w, *signals] + [w * x for x in now + prior])]
    other = (i // 5) * 25 + (i % 5) * 5 + peer[:, j] % 5
    np.testing.assert_array_equal(np.sort(other, axis=1), np.broadcast_to(np.arange(50), other.shape))

    def link(cues, actions):
        return stack([z * x for z in cues for x in actions])

    a, b = [link([z], now) for z in signals]
    return dict(
        base=base,
        step=np.c_[base, a],
        fire=np.c_[base, b],
        fire_source=np.c_[base, link([signals[1][r, other]], now)],
        fire_prior=np.c_[base, link([signals[1]], prior)],
        both=np.c_[base, a, b],
        source=np.c_[base, link([z[r, other] for z in signals], now)],
        prior=np.c_[base, link(signals, prior)],
    )


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    x = design(d, h)
    y = d.win.to_numpy()
    n = len(dev)
    w = weights(dev)
    rows = []
    for split in ("maps", "teams"):
        ref = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        q = {k: np.full(n, np.nan) for k in x}
        for _, _, a, b in folds(d, split == "maps"):
            for k, z in x.items():
                q[k][b] = fit(z, y, a, b)
        for k, p in q.items():
            if k == "base":
                continue
            assert np.isfinite(p).all()
            v = (ref + 0.5 * (p - q["base"])).clip(0, 1)
            loss = (ref - y[:n]) ** 2
            new = (v - y[:n]) ** 2
            rows.append(
                dict(
                    split=split,
                    model=k,
                    baseline=w @ loss,
                    brier=w @ new,
                    ece=score(v, y[:n], w)["ece"],
                    **interval(dev, w, loss - new),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "cuepairwin.csv", index=False)


if __name__ == "__main__":
    main()
