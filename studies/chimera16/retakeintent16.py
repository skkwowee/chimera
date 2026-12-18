"""Postplant forecasts from fixed clock, directed progress and responder assignment."""

import numpy as np
import pandas as pd
from escapescore16 import health
from history16 import DEST, OUT, development, folds, load_forecasts
from order16 import interval, score, sequence, weights
from routescore16 import forecast
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def design(h, broad=False):
    z = np.load(OUT / "retakeprogress-local.npz")
    ix = z["ix"]
    active = np.load(DEST / "observed_local.npy", mmap_mode="r")[ix, -1, 5:, 3] > 0
    x = h[ix, -1]
    live = x[:, :, 5] > 0
    ct = live[:, 5:]
    count = ct.sum(1)
    nt = live[:, :5].sum(1)
    clock = np.load(DEST / "clock_local.npy")[ix]
    elapsed = clock[:, 0]
    length = z["length"]
    dist = length[:, -1]
    kit = np.load(OUT / "kits-local.npy")[ix, -1, 5:] * ct
    perm = peer_index(live)[:, 5:] - 5

    def swap(v):
        a = np.take_along_axis(v, perm, 1)
        np.testing.assert_allclose(a.sum(1), v.sum(1), atol=1e-5)
        return a

    def mean(v):
        return (v * ct).sum(1) / count.clip(min=1)

    def best(v):
        return np.where(ct, v, -1e5).max(1)

    common = [
        nt,
        count,
        elapsed / 10,
        kit.sum(1),
        best(-dist) / 1000,
        mean(dist) / 1000,
        mean(np.exp(-dist / 500)),
        (elapsed >= 2).astype(float),
    ]
    for start in (0, 5):
        for j, scale in [(5, 100), (7, 5000)]:
            common.append((x[:, start : start + 5, j] * live[:, start : start + 5]).sum(1) / scale)
    state = np.column_stack(common)
    straight = np.linalg.norm(h[ix, -5::2, 5:, :3] - clock[:, None, None, 1:], axis=3)

    def progress(path):
        return np.where(elapsed[:, None] >= 2, (path[:, 0] - path[:, 2]).clip(-500, 500) / 500, 0) * ct

    step = progress(length)

    def features(k, m=None):
        slack = 40 - elapsed[:, None] - 10 + 5 * k - dist / 250
        spare = slack.clip(-10, 10) / 10
        static = np.c_[state, best(spare), mean(spare), mean(slack > 0)]
        if m is None:
            return static
        leader = np.where(ct, slack, -np.inf).argmax(1)
        return np.c_[
            static,
            mean(m),
            best(m),
            best(-m),
            mean(m > 0.2),
            mean(m < -0.2),
            mean(m * spare),
            m[np.arange(len(ix)), leader],
            mean(m * x[:, 5:, 5] / 100),
        ]

    if broad:
        use = (count >= 1) & ~active.any(1)
        team = np.delete(state, [4, 5, 6], axis=1)
        near = np.exp(-np.linalg.norm(x[:, :5, :3] - clock[:, None, 1:], axis=2) / 600) * live[:, :5]
        guard = np.load(OUT / "guardray-local.npz")["possible"][ix]
        motion = features(kit, step)
        attack = np.c_[motion, near.max(1), near.sum(1)]

        def add(area):
            a = guard[..., area].sum(2)
            if a.ndim == 3:
                a = a.mean(2)
            return np.c_[attack, a[:, -1], a.max(1), a.mean(1)]

        direct = state.copy()
        line = straight[:, -1]
        direct[:, 4:7] = np.c_[best(-line) / 1000, mean(line) / 1000, mean(np.exp(-line / 500))]
        variants = dict(
            team=team, direct=direct, state=state, actual=motion, attack=attack, guard=add(0), offset=add(slice(1, 5))
        )
        return ix[use], {k: v[use] for k, v in variants.items()}
    use = (count >= 2) & ~active.any(1)
    return ix[use], {
        k: v[use]
        for k, v in dict(
            state=state,
            clock=features(kit),
            actual=features(kit, step),
            peer=features(kit, swap(step)),
            kits=features(swap(kit), step),
            straight=features(kit, progress(straight)),
        ).items()
    }


def main(broad=False):
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    ix, features = design(h, broad)
    test = ix[ix < n]
    assert len(test) == (1671 if broad else 1131)
    rows = []
    for split in ("teams", "maps"):
        ref = forecast(split, {"hp": health(split)}, np.arange(n), np.eye(8)[sequence()[:n]])[0]["hp"]
        prob = {k: np.full(n, np.nan) for k in features}
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.isin(ix, tr)
            b = np.isin(ix, te)
            if not b.any():
                continue
            assert not np.intersect1d(tr, te).size
            for k, x in features.items():
                model = LogisticRegression(C=0.5, max_iter=500).fit(x[a], d.win.to_numpy()[ix[a]])
                prob[k][ix[b]] = model.predict_proba(x[b])[:, 1]
        pred = {"hp": ref}
        for key, v in prob.items():
            assert np.isfinite(v[test]).all()
            pred[key] = ref.copy()
            pred[key][test] = (v[test] + ref[test]) / 2
        for name, slope, bias in [("phase", 1, 0.25), ("sharp", 1.25, 0)]:
            pred[name] = ref.copy()
            pred[name][test] = expit(slope * logit(ref[test].clip(1e-6, 1 - 1e-6)) + bias)
        scopes = [("post", test), ("all", np.arange(n))]
        contrasts = [(k, "actual") for k in ("state", "clock", "peer", "kits", "straight", "phase", "sharp")]
        if broad:
            for tag in ("direct", "state"):
                pred["delta_" + tag] = ref.copy()
                pred["delta_" + tag][test] = np.clip(ref[test] + 0.5 * (prob[tag][test] - prob["team"][test]), 0, 1)
            solo = (h[test, -1, 5:, 5] > 0).sum(1) == 1
            scopes.extend([("solo", test[solo]), ("multi", test[~solo])])
            contrasts = [
                ("team", "state"),
                ("direct", "state"),
                ("delta_direct", "delta_state"),
                ("state", "actual"),
                ("actual", "attack"),
                ("attack", "guard"),
                ("offset", "guard"),
            ]
        for scope, idx in scopes:
            frame = dev.iloc[idx]
            w = weights(frame)
            y = frame.win.to_numpy()
            for a, b in [("hp", k) for k in pred if k != "hp"] + contrasts:
                u = pred[a][idx]
                v = pred[b][idx]
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        control=a,
                        model=b,
                        windows=len(frame),
                        reference=w @ ((u - y) ** 2),
                        **score(v, y, w),
                        **interval(frame, w, (u - y) ** 2 - (v - y) ** 2),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / ("retakebroad.csv" if broad else "retakeintent.csv"), index=False)


if __name__ == "__main__":
    import sys

    main("--broad" in sys.argv)
