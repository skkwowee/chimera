"""Test whether the responding player's weapon and teammate cover predict conversion."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import context, interval, score, weights
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def reactions(h):
    steps = np.load(OUT / "demosound-local.npz")["events"][:, :, :, 1]
    fire = np.load(OUT / "fireclock-local.npz")["counts"] > 0
    view = np.load(OUT / "pastview-local.npz")["possible"]
    side = np.arange(10) // 5
    ally = (side[:, None] == side) & ~np.eye(10, dtype=bool)
    blocks = []
    for t in (-4, -3, -2):
        x = h[:, t]
        live = x[:, :, 5] > 0
        foe = live[:, :, None] & live[:, None, :] & (side[:, None] != side)
        dist = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
        ev = steps[:, t]
        lag = ev[:, None, :, 1:2] / 32
        loc = x[:, :, None, :3] * (1 - lag) + h[:, t - 1, :, None, :3] * lag
        step = foe & (ev[:, None, :, 0] > 0) & (np.linalg.norm(loc - ev[:, None, :, 3:], axis=3) <= ev[:, None, :, 2])
        shot = foe & fire[:, t, None, :] & (dist <= 1500)
        seen = view[:, t] & foe
        cover = (ally.astype("f") @ seen.astype("f")) > 0

        # Hold the emitter position fixed across the three movement intervals.
        def motion(a, b, t=t, x=x):
            u = h[:, t + a, :, :3]
            v = h[:, t + b, :, :3]
            delta = x[:, None, :, :3] - u[:, :, None]
            retreat = np.linalg.norm(x[:, None, :, :3] - v[:, :, None], axis=3) - np.linalg.norm(delta, axis=3)
            az = np.rad2deg(np.arctan2(delta[..., 1], delta[..., 0]))

            def angle(k):
                return abs((h[:, t + k, :, None, 3] - az + 180) % 360 - 180)

            turn = angle(a) - angle(b)
            return [
                retreat > 25,
                turn > 15,
                np.linalg.norm(v - u, axis=2)[:, :, None] < 20,
                fire[:, t + b, :, None] if t + b >= -4 else np.zeros_like(retreat, bool),
            ]

        after = motion(0, 1)
        prior = motion(-2, -1)
        # Pre-cue firing in the earliest bin is unavailable. Omit it from both timing contrasts.
        fields = []
        for cue in (shot, step):
            fields.extend([(cue & z).any(2) for z in (foe, seen, cover, after[3], *after[:3], *prior[:3])])
        blocks.append(np.stack(fields, 2))
    return np.maximum.reduce(blocks).astype("f").reshape(len(h), 10, 2, 10)


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    live = h[:, -1, :, 5] > 0
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1]
    awp = (inv[:, :, 6] > 0) & live
    premium = inv[:, :, 6:10].any(2) & live
    cue = reactions(h)

    def diff(z):
        return z[:, :5].sum(1).astype(float) - z[:, 5:].sum(1)

    def pack(mask):
        return diff(cue * mask[:, :, None, None]).reshape(len(h), -1)

    aw = diff(awp)
    parity = diff(live) == 0
    state = np.c_[context(d, h)[1], diff(premium), aw, parity, np.sign(aw) * parity]
    actual = pack(awp)
    fake = pack(np.take_along_axis(awp, peer_index(live), axis=1))
    common = np.c_[state, pack(live)]
    models = dict(state=state, common=common)
    for k, v in [("actual", actual), ("peer", fake)]:
        a, b = v.reshape(len(h), 2, 10).transpose(1, 0, 2)
        base = np.c_[common, a[:, :4], b[:, :4]]
        models[k] = base
        models[k + "_post"] = np.c_[base, a[:, 4:7], b[:, 4:7]]
        models[k + "_prior"] = np.c_[base, a[:, 7:], b[:, 7:]]
    rows = []
    y = d.win.to_numpy()
    w = weights(dev)
    for split in ("teams", "maps"):
        p = np.load(OUT / f"conversion-{split}-local.npz")
        ref = p["current_awp"]
        raw = {k: np.full(n, np.nan) for k in models}
        for _, _, tr, te in folds(d, split == "maps"):
            if not len(te):
                continue
            assert not np.intersect1d(tr, te).size
            for k, v in models.items():
                fit = LogisticRegression(C=0.05, max_iter=500).fit(v[tr], y[tr])
                raw[k][te] = fit.predict_proba(v[te])[:, 1]
        for k in models:
            if k == "state":
                continue
            base = "state" if k == "common" else k.split("_")[0] if "_" in k else "common"
            shift = 0.5 * (raw[k] - raw[base])
            z = np.clip(ref + shift, 0, 1)
            assert np.isfinite(z).all()
            loss = (z - y[:n]) ** 2
            rows.append(
                dict(
                    split=split,
                    model=k,
                    baseline=base,
                    brier=w @ loss,
                    ece=score(z, y[:n], w)["ece"],
                    vs_incumbent=w @ ((p["ref"] - y[:n]) ** 2 - loss),
                    **interval(dev, w, (ref - y[:n]) ** 2 - loss),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "cueweapon.csv", index=False)


if __name__ == "__main__":
    main()
