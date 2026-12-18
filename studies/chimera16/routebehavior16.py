"""Development-only test of step emitters' territory conditional on 8 Hz motion."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import context, interval, score, weights
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def motion(h, live):
    pose = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    ok = (pose[..., 5] > 0).all(1)
    good = live & ok
    xyz = pose[..., :3]
    # Missing tracks use the five half-second snapshots for speed.
    speed = np.linalg.norm(np.diff(xyz[..., :2], axis=1), axis=3) * 8
    fallback = np.linalg.norm(np.diff(h[:, -5:, :, :2], axis=1), axis=3) * 2
    speed = np.where(good[:, None], speed, np.repeat(fallback, 4, axis=1)).clip(0, 300)
    displacement = np.linalg.norm(h[:, -1, :, :2] - h[:, -5, :, :2], axis=2)
    height = np.abs(np.diff(h[:, -5:, :, 2], axis=1)).sum(1)
    yaw = np.abs((np.diff(h[:, -5:, :, 3], axis=1) + 180) % 360 - 180).sum(1)
    fields = np.dstack(
        [
            speed.mean(1) / 250,
            speed.max(1) / 250,
            speed[:, -1] / 250,
            (speed > 140).mean(1),
            (speed > 140).any(1),
            (speed < 20).mean(1),
            displacement.clip(0, 500) / 500,
            height.clip(0, 125) / 125,
            yaw.clip(0, 180) / 180,
            h[:, -5:, :, 11].mean(1),
            ~ok,
        ]
    )
    assert np.isfinite(fields).all()
    return fields


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    y = d.win.to_numpy()
    n = len(dev)
    np.testing.assert_array_equal(dev.win, y[:n])
    w = weights(dev)
    cache = np.load(OUT / "territorycheck-local.npz")
    val = cache["val"][:, 2, 0]
    m = cache["marginal"]
    x = h[:, -1]
    live = x[:, :, 5] > 0
    peer = peer_index(live)
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1]

    def diff(z):
        return z[:, :5].sum(1).astype(float) - z[:, 5:].sum(1)

    v = val[:, 0] - val[:, 1]
    shots = np.load(OUT / "fireclock-local.npz")["counts"].any(1)
    e = np.load(OUT / "demosound-local.npz")["events"][:, :, :, 1, 0]
    step = e[:, -4:].any(1)
    traits = np.dstack([x[:, :, 5] / 100, x[:, :, 7] / 5000, shots, inv[:, :, 0], inv[:, :, 6]])
    dense = np.c_[
        context(d, h)[1],
        diff(inv[:, :, 6]),
        diff(inv[:, :, 6:10].any(2)),
        diff(live) == 0,
        v,
        v * x[:, 0, 13, None],
        diff(m[:, :, None] * traits),
    ]
    fields = motion(h, live)
    z = np.c_[dense, diff(fields * m[:, :, None]), diff(fields * live[:, :, None]) / 5]
    count = diff(step & live) / 5
    base = np.c_[z, count]
    models = dict(
        motion=z,
        total=base,
        actual=np.c_[base, diff(m * step)],
        rotated=np.c_[base, diff(m * np.take_along_axis(step, peer, axis=1))],
        older=np.c_[base, diff(m * e[:, :4].any(1))],
        timing=np.c_[base, diff(m * step), diff(m * e[:, -2:].any(1)), diff(m * e[:, -4:].sum(1)) / 8],
    )
    rows = []
    for split in ("teams", "maps"):
        mix = np.load(OUT / f"territorymix-{split}-local.npz")
        raw = np.load(OUT / f"territoryscore-{split}-local.npz")
        p = {k: np.full(n, np.nan) for k in models}
        for _, _, tr, te in folds(d, split == "maps"):
            if not len(te):
                continue
            assert not np.intersect1d(tr, te).size
            for k, f in models.items():
                est = LogisticRegression(C=0.1, max_iter=400).fit(f[tr], y[tr])
                p[k][te] = est.predict_proba(f[te])[:, 1]
        p = {k: np.clip(mix["pressure"] + 0.5 * (q - raw["state"]), 0, 1) for k, q in p.items()}
        p["previous"] = mix["pressure_player"]
        for a, b in [
            ("previous", "motion"),
            ("motion", "total"),
            ("motion", "actual"),
            ("total", "actual"),
            ("rotated", "actual"),
            ("older", "actual"),
            ("actual", "timing"),
            ("previous", "actual"),
        ]:
            gain = (p[a] - y[:n]) ** 2 - (p[b] - y[:n]) ** 2
            assert np.isfinite(gain).all()
            rows.append(
                dict(
                    split=split,
                    base=a,
                    model=b,
                    baseline=w @ (p[a] - y[:n]) ** 2,
                    brier=w @ (p[b] - y[:n]) ** 2,
                    ece=score(p[b], y[:n], w)["ece"],
                    **interval(dev, w, gain),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "routebehavior.csv", index=False)


if __name__ == "__main__":
    main()
