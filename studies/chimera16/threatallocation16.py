"""Can a team cover several distinct cue sources at once? Development only.

At -0.5s and cutoff compare aim at the same fixed source locations and
from the same initial origin. Share past cue locations within each side as
an upper-information scenario. No claim that anyone heard or relayed a cue.
"""

from itertools import permutations

import numpy as np
import pandas as pd
from eventowner16 import designs
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from sklearn.linear_model import LogisticRegression


def optimum(x):
    # Zero edges allow unmatched participants.
    best = np.zeros(len(x))
    for p in permutations(range(5)):
        best = np.maximum(best, x[:, np.arange(5), p].sum(1))
    return best


def cues(d, h):
    live = h[:, -1, :, 5] > 0
    opponent = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    viewed = np.load(OUT / "pastview-local.npz")["possible"][:, 4:8]
    seen = (viewed & opponent & live[:, None, :, None]).any(2)
    last = (seen * np.arange(4, 8)[None, :, None]).max(1)
    r, j = np.where(last > 0)
    loc = np.zeros((len(d), 10, 3))
    loc[r, j] = h[r, last[r, j] + 8, j, :3]
    age = np.where(last > 0, (8 - last) * 32, 999)
    core = np.load(OUT / "pulsefeatures-local.npz")["core"]
    for (s, demo), ix in d.groupby(["series", "demo"]).indices.items():
        pulse = np.load(OUT / "pulse_local" / f"{s}_{demo}.npz")["onset"]
        u, j = np.where(pulse[..., 0] > 0)
        r = ix[u]
        e = (1 - j[:, None] // 5) * 25 + np.arange(5) * 5 + j[:, None] % 5
        ok = (core[r[:, None], e, 2] > 0).any(1)
        lag = pulse[u, j, 0]
        take = ok & (lag >= 32) & (lag < age[r, j])
        loc[r[take], j[take]] = pulse[u[take], j[take], 2:]
        age[r[take], j[take]] = lag[take]
    return live, loc, (age < 999) & live


def make(d, h):
    live, loc, known = cues(d, h)
    team = np.arange(10) // 5
    target = (1 - team[:, None]) * 5 + np.arange(5)
    v = loc[:, target, :2] - h[:, -2, :, None, :2]
    bearing = np.arctan2(v[..., 1], v[..., 0])
    mask = live[:, :, None] & known[:, target]
    yaw = np.deg2rad(h[:, -2:, :, 3])
    a = np.exp(12 * (np.cos(yaw[:, :, :, None] - bearing[:, None]) - 1)) * mask[:, None]
    a = a.reshape(len(d), 2, 2, 5, 5)

    def signed(x):
        return x[:, :, 0] - x[:, :, 1]

    total = signed(a.sum((3, 4))) / 5
    rows = signed(a.max(4).sum(3))
    cols = signed(a.max(3).sum(3))
    main = np.c_[total, rows, cols, signed(a.max((3, 4))), known[:, 5:].sum(1) - known[:, :5].sum(1)]
    idx = np.arange(5)
    # Independently rotate known columns by observer, preserving both timepoints.
    active = known.reshape(len(d), 2, 5)[:, ::-1]
    perm = np.broadcast_to(idx, (len(d), 2, 5)).copy()
    for shift in range(4, 0, -1):
        alt = (idx + shift) % 5
        perm = np.where(active & active[:, :, alt], alt, perm)
    rot = a.copy()
    for i in range(1, 5):
        for _ in range(i):
            rot[:, :, :, i] = np.take_along_axis(rot[:, :, :, i], perm[:, None], axis=3)
    np.testing.assert_allclose(np.sort(a, axis=-1), np.sort(rot, axis=-1))

    def score(x):
        return signed(optimum(x.reshape(-1, 5, 5)).reshape(len(d), 2, 2))

    return main, score(a), score(rot)


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    w = weights(dev)
    n = len(dev)
    y = d.win.to_numpy()
    base, pre = designs(d, h)
    controls, actual, wrong = make(d, h)
    common = np.c_[base["step"], controls]
    variants = dict(
        marginal=common,
        before=np.c_[common, actual[:, 0]],
        joint=np.c_[common, actual],
        rotated=np.c_[common, wrong],
        placebo=np.c_[common, actual[:, 0], wrong[:, 1]],
    )
    rows = []
    for split in ("teams", "maps"):
        preds = {"base": np.load(OUT / f"eventowner-{split}-local.npz")["step"][0]}
        for key, x in variants.items():
            p = preds[key] = np.zeros(n)
            visits = np.zeros(n, int)
            for _, _, tr, te in folds(d, split == "maps"):
                tr = tr[pre[tr]]
                te = te[pre[te]]
                if not len(te):
                    continue
                visits[te] += 1
                assert not np.intersect1d(tr, te).size
                fit = LogisticRegression(C=0.1, max_iter=400).fit(x[tr], y[tr])
                assert fit.n_iter_.max() < 400
                p[te] = fit.predict_proba(x[te])[:, 1]
            np.testing.assert_array_equal(visits, pre[:n])
        np.savez(OUT / f"threatallocation-{split}-local.npz", **preds)
        for key, p in preds.items():
            for control, q in preds.items():
                if key == control:
                    continue
                gain = (q - y[:n]) ** 2 - (p - y[:n]) ** 2
                assert not gain[~pre[:n]].any()
                rows.append(
                    dict(
                        split=split,
                        model=key,
                        control=control,
                        changed=((abs(actual[:n] - wrong[:n]) > 1e-6).any(1) & pre[:n]).sum(),
                        **interval(dev, w, gain),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "threatallocation.csv", index=False)
    print(out[out.model == "joint"].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
