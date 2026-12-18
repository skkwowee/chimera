"""Nonlethal HP drops and next-half-second movement by survivors.

Damage source is unknown. Exclude the final damage bin from reaction
features and keep its HP change in the shared controls. Freeze the nearest
live enemy at the start of the damage bin for all radial comparisons.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from routeeconomy16 import features
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def build(d, h):
    state, pre = features(d, h)
    live = h[:, -1, :, 5] > 0
    hp = h[:, -5:, :, 5].astype(float)
    loss = np.maximum(0, -np.diff(hp, axis=1)) * live[:, None]
    anydrop = loss[:, :3].sum(1) > 0
    r, i = np.where(anydrop)
    t = np.argmax(loss[r, :3, i] > 0, axis=1) - 4
    assert (t <= -2).all()
    alt = peer_index(live)[r, i]
    same = alt == i
    sign = np.where(i < 5, 1.0, -1.0)

    def pack(a):
        v = np.zeros((len(h), a.shape[1]))
        np.add.at(v, r, a * sign[:, None])
        return v

    def diff(z):
        return z[..., :5].sum(-1) - z[..., 5:].sum(-1)

    def move(slot, k):
        other = h[r, t - 1, :, :3]
        valid = (np.arange(10) // 5 != slot[:, None] // 5) & (h[r, t - 1, :, 5] > 0)
        here = h[r, t - 1, slot, :3]
        dist = np.linalg.norm(other - here[:, None], axis=2)
        target = other[np.arange(len(r)), np.where(valid, dist, np.inf).argmin(1)]
        start = h[r, t + k - 1, slot]
        end = h[r, t + k, slot]
        speed = np.linalg.norm(end[:, :2] - start[:, :2], axis=1) / 125
        angle = abs((end[:, 3] - start[:, 3] + 180) % 360 - 180) / 90
        retreat = (np.linalg.norm(end[:, :3] - target, axis=1) - np.linalg.norm(start[:, :3] - target, axis=1)) / 125
        return np.c_[speed.clip(0, 1.5), angle, retreat.clip(-1, 1), end[:, 11] - start[:, 11]]

    prior = move(i, -1)
    after = move(i, 1)
    other = move(alt, 1)
    before = move(i, -2)
    fired = np.load(OUT / "fireclock-local.npz")["counts"]
    shot = fired[r, t + 1, i] > 0
    x = state["clock_linear"]
    common = np.c_[
        x,
        diff(loss) / 100,
        diff((loss > 0).astype(float)),
        pack(np.c_[h[r, -1, i, 5] / 100, h[r, -1, i, 7] / 5000, same, fired[r, t, i] > 0, prior]),
    ]
    models = dict(
        state=x,
        common=common,
        post=np.c_[common, pack(after)],
        peer=np.c_[common, pack(other)],
        earlier=np.c_[common, pack(before)],
        reply=np.c_[common, pack(shot[:, None])],
        peer_fire=np.c_[common, pack((fired[r, t + 1, alt] > 0)[:, None])],
        joint=np.c_[common, pack(np.c_[after, shot])],
    )
    return models, pre, anydrop, loss


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    y = d.win.to_numpy()
    designs, pre, drop, loss = build(d, h)
    use = pre[:n] & drop[:n].any(1)
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"phasepatch-{split}-local.npz")["clock"]
        raw = {k: np.zeros(n) for k in designs}
        for _, _, tr, te in folds(d, split == "maps"):
            tr = tr[pre[tr]]
            te = te[pre[te]]
            if not len(te):
                continue
            assert not np.intersect1d(tr, te).size
            for k, x in designs.items():
                raw[k][te] = LogisticRegression(C=0.1, max_iter=400).fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]
        for k in designs:
            if k == "state":
                continue
            base = "state" if k == "common" else "common"
            ix = pre[:n] & (loss[:n].sum((1, 2)) > 0) if k == "common" else use
            p = np.clip(ref + 0.5 * ix * (raw[k] - raw[base]), 0, 1)
            assert np.isfinite(p).all()
            np.testing.assert_array_equal(p[~ix], ref[~ix])
            gain = (ref - y[:n]) ** 2 - (p - y[:n]) ** 2
            rows.append(
                dict(
                    split=split,
                    model=k,
                    base=base,
                    windows=ix.sum(),
                    rounds=len(dev[ix].drop_duplicates(["series", "demo", "round"])),
                    brier=w @ (p - y[:n]) ** 2,
                    ece=score(p, y[:n], w)["ece"],
                    subset_gain=w @ gain / w[ix].sum(),
                    **interval(dev, w, gain),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "painresponse.csv", index=False)


if __name__ == "__main__":
    main()
