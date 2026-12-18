"""Forward-only soft assignment of opponents and cost of switching coverage."""

import numpy as np
import pandas as pd
from firstrike16 import angles
from history16 import OUT, development, folds, load_forecasts
from order16 import context, interval, score, weights
from sklearn.linear_model import LogisticRegression, Ridge
from social16 import peer_index


def assignments(h, mode="both"):
    persistent = not mode.startswith("static_")
    mode = mode.removeprefix("static_")
    view = np.load(OUT / "pastview-local.npz")["possible"]
    shots = np.load(OUT / "fireclock-local.npz")["counts"] > 0
    steps = np.load(OUT / "demosound-local.npz")["events"][:, :, :, 1]
    s = np.arange(10) // 5
    p = np.zeros((len(h), 10, 10), dtype="f")
    hist = []
    for t in range(-9, 0):
        x = h[:, t]
        live = x[:, :, 5] > 0
        valid = live[:, :, None] & live[:, None, :] & (s[:, None] != s)
        dist, aim = angles(x)
        sound = np.zeros_like(p)
        if t >= -8 and mode not in ("silent", "gun"):
            e = steps[:, t]
            lag = e[:, None, :, 1:2] / 32
            loc = lag * h[:, t - 1, :, None, :3] + (1 - lag) * x[:, :, None, :3]
            within = (e[:, None, :, 0] > 0) & (np.linalg.norm(loc - e[:, None, :, 3:], axis=3) <= e[:, None, :, 2])
            sound += within
        if t >= -4 and mode not in ("silent", "step"):
            sound += shots[:, t, None, :] * np.exp(-dist / 1200)
        if mode == "wrong":
            sound = np.take_along_axis(sound, peer_index(live)[:, None, :], axis=2)
        # Include unassigned mass and a persistent prior. Never smooth from later frames.
        evidence = (
            valid
            * (0.03 + aim * (1 + 7 * view[:, t] + sound) + 0.25 * view[:, t] + 0.12 * sound)
            * np.exp(-dist / 2500)
        )
        z = evidence * (1 + 3 * p) if persistent else evidence
        p = z / (1 + z.sum(2, keepdims=True))
        assert (p.sum(2) < 1.00001).all()
        hist.append(p)
    return hist, shots, view


def build(h, mode="both"):
    hist, shots, view = assignments(h, mode)
    x = h[:, -1]
    live = x[:, :, 5] > 0
    perm = peer_index(live)
    cur = hist[-1]
    dist, aim = angles(x)
    valid = live[:, :, None] & live[:, None, :] & (np.arange(10)[:, None] // 5 != np.arange(10) // 5)
    base = np.dstack(
        [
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
            cur.max(2),
            cur.sum(1),
            cur.max(1),
        ]
    )

    def cost(old, new):
        # Rows are observers, columns are opponents. A teammate loses focus on
        # the new target while the switching observer drops a different one.
        gained = np.maximum(new - old, 0)
        lost = np.maximum(old - new, 0)
        takeover = (gained * (lost.sum(1, keepdims=True) - lost)).sum(2)
        uncovered = np.prod(1 - new, axis=1)
        abandoned = lost.sum(1) * uncovered
        freed = (lost * takeover[:, :, None]).sum(1) * uncovered
        return np.dstack([lost.sum(1), gained.sum(1), abandoned, takeover, freed * 10, freed * new.max(2) * 10])

    a = cost(hist[-2], cur)
    fake = cost(hist[-2][np.arange(len(h))[:, None], perm], cur)
    prior = cost(hist[-4], hist[-3])
    common = np.dstack([base, a[:, :, :4]])
    return live, dict(
        base=base,
        coverage=common,
        actual=np.dstack([common, a[:, :, 4:]]),
        rotated=np.dstack([common, fake[:, :, 4:]]),
        prior=np.dstack([common, prior[:, :, 4:]]),
    )


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    y = d.win.to_numpy()
    live, models = build(h)
    ticks = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[:, :, :, 0]
    target = ((ticks > 0) & (ticks <= 128)).any(2).astype(float)
    state = context(d, h)[1]
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"conversion-{split}-local.npz")["current_awp"]
        raw = {}
        for name, z in models.items():
            v = (z * live[:, :, None]).reshape(len(d), 2, 5, -1)
            agg = np.c_[state, v.sum(2).reshape(len(d), -1), v.max(2).reshape(len(d), -1)]
            win = np.full(n, np.nan)
            damage = np.zeros((n, 10))
            for _, _, tr, te in folds(d, split == "maps"):
                if not len(te):
                    continue
                assert not np.intersect1d(tr, te).size
                win[te] = LogisticRegression(C=0.05, max_iter=400).fit(agg[tr], y[tr]).predict_proba(agg[te])[:, 1]
                reg = Ridge(alpha=50).fit(z[tr][live[tr]], target[tr][live[tr]])
                damage[te] = reg.predict(z[te].reshape(-1, z.shape[2])).reshape(-1, 10).clip(0, 1)
            assert np.isfinite(win).all()
            mse = (((damage - target[:n]) ** 2) * live[:n]).sum(1) / live[:n].sum(1)
            raw[name] = win, mse
            key = "base" if name in ("base", "coverage") else "coverage"
            b, m = raw[key]
            pred = np.clip(ref + 0.5 * (win - b), 0, 1)
            for task, loss, gain in [
                ("player", mse, m - mse),
                ("round", (pred - y[:n]) ** 2, (ref - y[:n]) ** 2 - (pred - y[:n]) ** 2),
            ]:
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        model=name,
                        baseline=key,
                        brier=w @ loss,
                        ece=score(pred, y[:n], w)["ece"] if task == "round" else None,
                        **interval(dev, w, gain),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "uncovered.csv", index=False)


if __name__ == "__main__":
    main()
