"""Static shared coverage before injury. Development-only offline replay geometry.
Use teammate positions and map mesh only. Exclude dynamic blockers, attention
and aim. Distinct from actual sight. Control for the size of each visible set.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from coachbackup16 import signals
from forkangle16 import Angles
from history16 import OUT, development, folds, load_forecasts
from pairpaths16 import graph
from sight16 import clear
from sklearn.linear_model import LogisticRegression


def overlap(d, h, r, i, j):
    xyz = h[r[:, None], -1, np.c_[i, j], :3].astype(float)
    result = np.zeros((len(r), 6))
    for name, ix in d.iloc[r].groupby("map").indices.items():
        tree, _ = graph(Path.home() / ".awpy/navs" / f"de_{name}.json")
        scene = Angles(name, tree)
        for k in ix:
            view = []
            for pos in xyz[k]:
                ids = np.asarray(tree.query_ball_point(pos, 1500), dtype=int)
                end = tree.data[ids] + [0, 0, 32]
                view.append(
                    set(ids[clear(scene.scene, np.broadcast_to(pos + [0, 0, 64], end.shape), end)])
                    if len(ids)
                    else set()
                )
            a, b = view
            common = len(a & b)
            result[k] = [
                np.log1p(len(a)),
                np.log1p(len(b)),
                common / max(1, len(a)),
                common / max(1, len(b)),
                common / max(1, len(a | b)),
                np.log1p(common),
            ]
        del scene
    return result


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, i, j, rules = signals(h)
    fired = np.load(OUT / "fireclock-local.npz")["counts"] > 0
    clean = h[r, -3, j, 5] == h[r, -1, j, 5]
    cue = clean & fired[r, 3, j] & ~fired[r, 2, j]
    rows = []
    for name, mask in dict(shot=rules["near"] & cue, injury=rules["injury"]).items():
        f = d.iloc[r][["series", "demo", "round", "seconds"]].reset_index(drop=True).assign(slot=i)
        k = np.sort(
            f[mask].sort_values("seconds").drop_duplicates(["series", "demo", "round", "slot"]).index.to_numpy()
        )
        rr, a, b = r[k], i[k], j[k]
        v = overlap(d, h, rr, a, b)
        path = np.load(OUT / "pairpaths-local.npy", mmap_mode="r")[rr, -1, a, b]
        ray = np.load(OUT / "sightpast-local.npy", mmap_mode="r")[rr, -1, a, b].any(1)
        x = h[:, -1]
        move = np.linalg.norm(x[:, :, :2] - h[:, -2, :, :2], axis=2)
        basic = np.c_[
            a // 5,
            d.seconds.to_numpy()[rr] / 100,
            x[rr, a, 13],
            x[rr, a, 5] / 100,
            x[rr, b, 5] / 100,
            path[:, 0] / 600,
            move[rr, a] / 120,
            move[rr, b] / 120,
        ]
        route = np.c_[basic, path[:, 1] / 1000, path[:, 2], ray, abs(x[rr, a, 2] - x[rr, b, 2]) / 150]
        marginal = np.c_[route, v[:, :2]]
        designs = dict(basic=basic, route=route, marginal=marginal, shared=np.c_[marginal, v[:, 2:]])
        damage = np.load(OUT / "outcomes-local.npz")["damage"]
        first = np.minimum(
            np.where(damage[rr, a] > 0, damage[rr, a], 999), np.where(damage[rr, :, a] > 0, damage[rr, :, a], 999)
        )
        other = (damage[rr, b] > 0) | (damage[rr, :, b] > 0)
        lead = np.where(other, first, 999).min(1)
        y = lead <= 320
        use = rr < n
        assert np.array_equal(use, np.arange(len(rr)) < use.sum())
        if name == "injury":
            assert y[use].sum() == 115
        for split in ("teams", "maps"):
            for key, z in designs.items():
                p = np.full(use.sum(), np.nan)
                for _, _, tr, te in folds(d, split == "maps"):
                    train = np.isin(rr, tr)
                    test = np.flatnonzero(np.isin(rr, te))
                    if not len(test):
                        continue
                    assert not train[test].any() and np.isnan(p[test]).all()
                    fit = LogisticRegression(C=0.1, max_iter=300).fit(z[train], y[train])
                    assert fit.n_iter_.max() < 300
                    p[test] = fit.predict_proba(z[test])[:, 1]
                assert np.isfinite(p).all()
                for t in (0, 0.2, 0.3, 0.4):
                    ix = np.flatnonzero(p >= t)
                    if not len(ix):
                        continue
                    hit = y[ix]
                    rows.append(
                        dict(
                            cue=name,
                            split=split,
                            model=key,
                            threshold=t,
                            calls=len(ix),
                            hits=hit.sum(),
                            precision=hit.mean(),
                            forecast=p[ix].mean(),
                            hits_2s=(hit & (lead[ix] >= 128)).sum(),
                            brier=np.mean((p[ix] - hit) ** 2),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "backupangles.csv", index=False)
    print(out[out.threshold == 0].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
