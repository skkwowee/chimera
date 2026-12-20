"""Retrospective candidate race within half a second of known firearm injury.
Three outcomes: neither or tie, ally first, original shooter first. No later
observations enter the features. Static rays and aim are spectator estimates.
"""

import numpy as np
import pandas as pd
from allyangle16 import geometry
from history16 import OUT, development, folds, load_forecasts
from impacthelper16 import candidates
from order16 import interval, weights
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from social16 import peer_index


def design(d, h):
    r, j, idx, k, x, hit, lag, _ = candidates(d, h)
    e = r[idx]
    victim = j[idx]
    z = np.load(OUT / "retaliate-local.npz")
    age, src = z["event"][e, victim, :2].T
    race = z["race"][e, victim, k]
    a = np.where(hit, lag, 33)
    b = np.where(race[:, 1] > 0, race[:, 1], 33)
    y = np.select([a < b, b < a], [1, 2], default=0)
    f = np.load(OUT / "allyangle-local.npy")
    back = geometry(d, h, r, j, idx, k, incoming=True)
    np.save(OUT / "allyduel-geometry-local.npy", back)
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")
    t = 15 - age // 8

    def aim(u):
        source = pose[e, u, src]
        yaw, pitch = np.deg2rad(source[:, 3:5]).T
        axis = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]

        def unit(slot):
            v = pose[e, u, slot, :3] - source[:, :3]
            return v / np.linalg.norm(v, axis=1, keepdims=True).clip(min=1)

        def angle(v, w):
            return np.rad2deg(np.arccos((v * w).sum(1).clip(-1, 1)))

        return angle(axis, unit(k)), angle(unit(victim), unit(k))

    err, angle = aim(t)
    old, _ = aim(t - 1)
    side = np.c_[np.exp(-angle / 10), np.exp(-angle / 30), (old - err).clip(-45, 45) / 45, race[:, 0], race[:, 2] > 0]
    ids = np.full((len(r), 10), -1)
    ids[idx, k] = np.arange(len(e))
    alt = ids[idx, peer_index(ids >= 0)[idx, k]]
    assert np.array_equal(idx[alt], idx)
    start = np.c_[x["full"], f[:, 0]]
    both = np.c_[start, back[:, 0]]
    models = dict(
        base=x["full"],
        outgoing=start,
        both=both,
        angle=np.c_[both, side[:, :2]],
        other=np.c_[both, side[:, 2:]],
        wrong=np.c_[start, back[alt, 0]],
        line=np.c_[both, side],
        forward=np.c_[both, side, back[:, 1:3].reshape(len(e), -1)],
        reverse=np.c_[both, side, back[:, 3:].reshape(len(e), -1)],
    )
    return e, idx, k, models, y, np.minimum(a, b)


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    e, idx, k, models, y, t = design(d, h)
    use = e < n
    f = d.iloc[e[use]].reset_index(drop=True)
    w = weights(f)
    rows = []
    calls = []
    for split in ("teams", "maps"):
        pred = {key: np.full((len(e), 3), np.nan) for key in models}
        for _, _, tr, te in folds(d, split == "maps"):
            a, b = np.isin(e, tr), np.isin(e, te)
            if not b.any():
                continue
            assert not set(d.series.iloc[e[a]]) & set(d.series.iloc[e[b]])
            for key, v in models.items():
                scale = StandardScaler()
                m = LogisticRegression(C=0.01, max_iter=400).fit(scale.fit_transform(v[a]), y[a])
                assert m.n_iter_.max() < 400 and np.isnan(pred[key][b]).all()
                pred[key][b] = m.predict_proba(scale.transform(v[b]))
        p = {key: q[use] for key, q in pred.items()}
        np.savez(OUT / f"allyduel-{split}-local.npz", e=e[use], idx=idx[use], k=k[use], **p)
        target = y[use]
        loss = {}
        for key, q in p.items():
            np.testing.assert_allclose(q.sum(1), 1)
            loss[key] = (q - np.eye(3)[target]) ** 2
            best = q[:, 1:].max(1)
            top = pd.Series(best).groupby(idx[use]).idxmax().to_numpy()
            direction = q[:, 1:].argmax(1) + 1
            for threshold in [0.1, 0.2, 0.4]:
                for category in [1, 2]:
                    ix = top[(best[top] >= threshold) & (direction[top] == category)]
                    if not len(ix):
                        continue
                    good = ix[target[ix] == category]
                    calls.append(
                        dict(
                            split=split,
                            model=key,
                            level=threshold,
                            category=category,
                            eligible=len(top),
                            calls=len(ix),
                            hits=len(good),
                            opposite=(target[ix] == 3 - category).sum(),
                            misses=len(ix) - len(good),
                            forecast=best[ix].mean(),
                            rate=len(good) / len(ix),
                            lead=np.median(t[use][good]) / 64 if len(good) else np.nan,
                        )
                    )
        for key, ctrl in [
            ("outgoing", "base"),
            ("both", "outgoing"),
            ("both", "wrong"),
            ("line", "both"),
            ("angle", "both"),
            ("line", "other"),
            ("line", "angle"),
            ("line", "base"),
            ("forward", "line"),
            ("forward", "reverse"),
        ]:
            delta = loss[ctrl] - loss[key]
            rows.append(
                dict(
                    split=split,
                    model=key,
                    control=ctrl,
                    brier=w @ loss[key].sum(1),
                    ally=w @ delta[:, 1],
                    shooter=w @ delta[:, 2],
                    **interval(f, w, delta.sum(1)),
                )
            )
    out = pd.DataFrame(rows)
    alerts = pd.DataFrame(calls)
    out.to_csv(OUT / "allyduel.csv", index=False)
    alerts.to_csv(OUT / "allyduelcalls.csv", index=False)
    print(out.round(6).to_string(index=False))
    print(alerts.query("split=='maps' and level==.2").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
