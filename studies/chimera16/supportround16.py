"""Preplant winner refits for available help after activity, development only.
Keep support and cue marginals fixed when rotating which surviving actor
gets a support score. Scores reflect potential proximity, not a known trade.
"""

import numpy as np
import pandas as pd
from eventowner16 import designs
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def variants(d, h):
    base, pre = designs(d, h)
    live = h[:, -1, :, 5] > 0
    view = np.load(OUT / "pastview-local.npz")
    kind, clip, reload = np.load(OUT / "readystate-local.npy", mmap_mode="r")[:, -1].transpose(2, 0, 1)
    ready = live & (kind >= 4) & (clip > 0) & (reload == 0) & (view["flash"][:, -1] <= 0)
    same = np.arange(10)[:, None] // 5 == np.arange(10) // 5
    # helper i can approach actor j
    valid = ready[:, :, None] & live[:, None, :] & same & ~np.eye(10, dtype=bool)
    paths = np.load(OUT / "pairpaths-local.npy", mmap_mode="r")[:, -1]
    clear = np.load(OUT / "sightpast-local.npy", mmap_mode="r")[:, -1].any(3)
    direct = np.exp(-paths[..., 0] / 600) * valid
    route = np.exp(-paths[..., 3] / 600) * valid
    visible = clear & ~view["smoke"][:, -1]
    gap = direct.max(1)
    terrain = np.stack([route.max(1), (direct * clear).max(1), (direct * visible).max(1)], axis=2)
    fire = np.load(OUT / "fireclock-local.npz")["counts"][:, -2:].any(1)
    step = np.load(OUT / "demosound-local.npz")["events"][:, -2:, :, 1, 0].any(1)
    hurt = h[:, -1, :, 5] < h[:, -3, :, 5]
    cues = np.stack([hurt, fire, step], axis=2) * live[:, :, None]

    def diff(z):
        return z[:, :5].sum(1).astype(float) - z[:, 5:].sum(1)

    count = live.reshape(len(d), 2, 5).sum(2)
    mean = np.repeat(cues.reshape(len(d), 2, 5, 3).sum(2) / count[:, :, None], 5, axis=1)
    centered = (cues - mean) * live[:, :, None]
    shared = np.c_[base["step"], diff(cues), diff(ready), diff(gap), diff(gap[:, :, None] * centered)]
    geo = np.c_[shared, diff(terrain)]

    def cross(v):
        return diff(v[:, :, :, None] * centered[:, :, None, :]).reshape(len(d), -1)

    actual = cross(terrain)
    peer = peer_index(live)
    shifted = terrain[np.arange(len(d))[:, None], peer]
    np.testing.assert_allclose(diff(shifted), diff(terrain), atol=1e-6)
    return dict(
        shared=shared,
        geo=geo,
        aligned=np.c_[geo, actual],
        rotated=np.c_[geo, cross(shifted)],
        hurt=np.c_[geo, actual[:, ::3]],
        fire=np.c_[geo, actual[:, 1::3]],
        step=np.c_[geo, actual[:, 2::3]],
    ), pre


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    y = d.win.to_numpy()
    xs, pre = variants(d, h)
    rows = []
    for split in ("teams", "maps"):
        pred = {"base": np.load(OUT / f"eventowner-{split}-local.npz")["step"][0]}
        for name, z in xs.items():
            p = pred[name] = np.zeros(n)
            visits = np.zeros(n, int)
            for _, _, tr, te in folds(d, split == "maps"):
                tr = tr[pre[tr]]
                te = te[pre[te]]
                if not len(te):
                    continue
                assert not np.intersect1d(tr, te).size
                visits[te] += 1
                fit = LogisticRegression(C=0.1, max_iter=400).fit(z[tr], y[tr])
                assert fit.n_iter_.max() < 400
                p[te] = fit.predict_proba(z[te])[:, 1]
            np.testing.assert_array_equal(visits, pre[:n])
        np.savez(OUT / f"supportround-{split}-local.npz", **pred)
        for key, p in pred.items():
            for ctrl in ("base", "shared", "geo", "rotated"):
                if key == ctrl:
                    continue
                gain = (pred[ctrl] - y[:n]) ** 2 - (p - y[:n]) ** 2
                assert not gain[~pre[:n]].any()
                by = pd.Series(w * gain).groupby(dev.series.to_numpy()).sum()
                keep = ~dev.series.isin(by.nlargest(2).index).to_numpy()
                rows.append(
                    dict(
                        split=split,
                        model=key,
                        control=ctrl,
                        omit_two=np.average(gain[keep], weights=w[keep]),
                        **interval(dev, w, gain),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "supportround.csv", index=False)
    print(out[(out.control == "geo") | (out.model == "aligned")].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
