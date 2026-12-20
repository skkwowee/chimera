"""Retrospective responder ranking at earlier pose samples.
Keep the same known impact roles and pre-impact candidate pool to isolate
pose timing. No action history, event fields, HP or future inputs in model.
The competing shooter outcome is used only to score the conditional subset.
"""

import numpy as np
import pandas as pd
from forkangle16 import Angles
from history16 import OUT, development, folds, load_forecasts
from impacthelper16 import candidates
from impactoccur16 import fit
from sight16 import clear


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, j, idx, k, _, hit, lag, prior = candidates(d, h)
    e = r[idx]
    v = j[idx]
    data = np.load(OUT / "retaliate-local.npz")
    age, src = data["event"][e, v, :2].T
    race = data["race"][e, v, k]
    same = data["answer"][e, v, k, 6:].any(1) | (race[:, 3] > 0)
    _, start, count = np.unique(idx, return_index=True, return_counts=True)
    fresh = ~np.logical_or.reduceat(prior.any(1) | same | (race[:, 2] > 0), start)
    out = np.where(hit, lag, 33)
    first = np.minimum.reduceat(out, start)
    incoming = np.minimum.reduceat(np.where(race[:, 1] > 0, race[:, 1], 33), start)
    take = (e[start] < n) & fresh & (count >= 2)
    event = take & (first < incoming)
    assert event.sum() == 45 and take.sum() == 1049
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")
    inputs = {}
    for offset in (0, 1, 2):
        t = 15 - age // 8 - offset
        assert (t >= 0).all() and ((16 - t) * 8 > age).all()
        point = pose[e, t, k]
        attacker = pose[e, t, src]
        assert (point[:, 5] > 0).all() and (attacker[:, 5] > 0).all()
        a = point[:, :3].copy()
        b = attacker[:, :3].copy()
        a[:, 2] += 64
        b[:, 2] += 45
        dist = np.linalg.norm(b - a, axis=1)
        assist = np.linalg.norm(point[:, :3] - pose[e, t, v, :3], axis=1)
        yaw, pitch = np.deg2rad(point[:, 3:5]).T
        axis = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
        cosine = ((b - a) * axis).sum(1) / dist.clip(min=1)
        aim = np.exp(-np.degrees(np.arccos(cosine.clip(-1, 1))) / 10)
        inputs[offset] = (a, b, np.c_[np.exp(-dist / 800), np.exp(-assist / 800), aim, cosine])
    ray = np.zeros((len(e), 3), bool)
    for name, ix in d.iloc[e].groupby("map").indices.items():
        mesh = Angles(name, None)
        for offset, (a, b, _) in inputs.items():
            ray[ix, offset] = clear(mesh.scene, a[ix], b[ix])
    models = {}
    for offset, (_, _, f) in inputs.items():
        models[f"pose{offset}"] = f
        models[f"ray{offset}"] = np.c_[f, ray[:, offset], ray[:, offset] * f[:, 2]]
    rows = []
    for split in ("teams", "maps"):
        pred = {key: np.full(len(e), np.nan) for key in models}
        for _, _, tr, te in folds(d, split == "maps"):
            a, b = np.isin(e, tr), np.isin(e, te)
            if not b.any():
                continue
            assert not set(d.series.iloc[e[a]]) & set(d.series.iloc[e[b]])
            for key, x in models.items():
                pred[key][b] = fit(x, hit, a, b)
        pred["line"] = np.full(len(e), np.nan)
        pred["line"][e < n] = np.load(OUT / f"allyduel-{split}-local.npz")["line"][:, 1]
        for key, p in pred.items():
            assert np.array_equal(np.isfinite(p), e < n)
            best = np.lexsort((k, -p, idx))[start]
            good = event & (out[best] == first)
            if key == "line":
                assert good.sum() == 45
            for level in (0, 0.1, 0.2):
                mask = take & (p[best] >= level)
                if not mask.any():
                    continue
                rows.append(
                    dict(
                        split=split,
                        model=key,
                        threshold=level,
                        eligible=take.sum(),
                        calls=mask.sum(),
                        events=event[mask].sum(),
                        correct=good[mask].sum(),
                        misses=mask.sum() - good[mask].sum(),
                        precision=good[mask].mean(),
                        lead=np.median(first[mask & good]) / 64 if (mask & good).any() else np.nan,
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "allylag.csv", index=False)
    print(table.query("split=='maps' and threshold!=.1").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
