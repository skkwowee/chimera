"""Control which living opponent receives each cue while preserving its source.

Same static equations and ridge as uncovered16 and coveragecue16. The two
last half-second frames suffice. None of these are listener receipts.
"""

import numpy as np
import pandas as pd
from firstrike16 import angles
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from sklearn.linear_model import Ridge
from social16 import peer_index


def designs(h, extra=False):
    view = np.load(OUT / "pastview-local.npz")["possible"]
    shots = np.load(OUT / "fireclock-local.npz")["counts"] > 0
    steps = np.load(OUT / "demosound-local.npz")["events"][:, :, :, 1]
    s = np.arange(10) // 5
    old = {}
    for t in (-2, -1):
        x = h[:, t]
        live = x[:, :, 5] > 0
        valid = live[:, :, None] & live[:, None, :] & (s[:, None] != s)
        dist, aim = angles(x)
        e = steps[:, t]
        lag = e[:, None, :, 1:2] / 32
        loc = lag * h[:, t - 1, :, None, :3] + (1 - lag) * x[:, :, None, :3]
        step = ((e[:, None, :, 0] > 0) & (np.linalg.norm(loc - e[:, None, :, 3:], axis=3) <= e[:, None, :, 2])).astype(
            "f"
        )
        gun = shots[:, t, None, :] * np.exp(-dist / 1200)
        perm = peer_index(live)
        swapped_step = np.take_along_axis(step, perm[:, :, None], axis=1)
        swapped_gun = np.take_along_axis(gun, perm[:, :, None], axis=1)
        sound = step + gun
        mean = (sound * valid).sum(1, keepdims=True) / valid.sum(1, keepdims=True).clip(min=1)
        peak = (sound * valid).max(1, keepdims=True)
        if t == -1:
            common = [
                x[:, :, 5] / 100,
                x[:, :, 7] / 5000,
                x[:, :, 13],
                shots[:, -1],
                shots.any(1),
                (np.exp(-dist / 800) * valid).max(2),
                (aim * valid).max(2),
                (aim * valid).max(1),
                (view[:, -1] & valid).any(2),
                (view[:, -1] & valid).any(1),
            ]
        variants = dict(
            actual=sound,
            swapped=swapped_step + swapped_gun,
            swapped_step=swapped_step + gun,
            swapped_gun=step + swapped_gun,
            broadcast_mean=mean,
            broadcast_peak=peak,
            emitter=(e[:, None, :, 0] > 0).astype("f") + shots[:, t, None, :],
        )
        if extra:
            moving = np.linalg.norm(x[:, :, :2] - h[:, t - 1, :, :2], axis=2) > 70
            variants.update(
                silent=np.zeros_like(sound),
                gun=gun,
                motion=gun + ((dist <= 1000) & moving[:, None, :]),
                nearby=gun + (dist <= 1000),
                fixed=gun + ((dist <= 1000) & (e[:, None, :, 0] > 0)),
                lag=shots[:, t - 2, None, :] * np.exp(-dist / 1200)
                + ((dist <= 1000) & (steps[:, t - 2, None, :, 0] > 0)),
            )
        for name, v in variants.items():
            if name in ("actual", "swapped", "swapped_step", "swapped_gun", "broadcast_mean"):
                np.testing.assert_allclose((v * valid).sum(1), (sound * valid).sum(1), atol=1e-6)
            z = valid * (0.03 + aim * (1 + 7 * view[:, t] + v) + 0.25 * view[:, t] + 0.12 * v) * np.exp(-dist / 2500)
            p = z / (1 + z.sum(2, keepdims=True))
            if t == -2:
                old[name] = p
                continue
            gained = np.maximum(p - old[name], 0)
            lost = np.maximum(old[name] - p, 0)
            takeover = (gained * (lost.sum(1, keepdims=True) - lost)).sum(2)
            abandoned = lost.sum(1) * np.prod(1 - p, axis=1)
            yield (
                name,
                live,
                np.dstack(
                    [*common, p.max(2), p.sum(1), p.max(1), lost.sum(1), gained.sum(1), abandoned, takeover]
                ).astype(float),
            )


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    t = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[:, :, :, 0]
    y = ((t > 0) & (t <= 128)).any(2).astype(float)
    rows = []
    losses = {}
    check = pd.read_csv(OUT / "coveragecue.csv")
    for mode, live, z in designs(h):
        for split in ("teams", "maps"):
            p = np.full((n, 10), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                if not len(te):
                    continue
                reg = Ridge(alpha=50).fit(z[tr][live[tr]], y[tr][live[tr]])
                p[te] = reg.predict(z[te].reshape(-1, z.shape[-1])).reshape(-1, 10).clip(0, 1)
            assert np.isfinite(p).all()
            mse = (((p - y[:n]) ** 2) * live[:n]).sum(1) / live[:n].sum(1)
            if mode == "actual":
                val = check.loc[
                    (check.split == split) & (check.baseline == "static_silent") & (check.model == "static_both"),
                    "brier",
                ].item()
                np.testing.assert_allclose(w @ mse, val, atol=1e-8)
                losses[split] = mse
            else:
                rows.append(
                    dict(
                        split=split,
                        control=mode,
                        brier=w @ mse,
                        actual=w @ losses[split],
                        **interval(dev, w, mse - losses[split]),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "receiver.csv", index=False)


if __name__ == "__main__":
    main()
