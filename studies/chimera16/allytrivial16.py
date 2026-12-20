"""Conditional top-helper assignment after fresh sampled firearm injuries.
Simple geometry 1..8 ticks pre-hit, lagged 8 further ticks. Prior frame
holds coarse crouch fixed. Wrong shooter cycles to the next living enemy,
only compared with corresponding true-target subset. Static map rays omit
utility. Ties split credit evenly. Observed ally-first events are a small
selected subset and do not establish prospective reaction prediction.
"""

import numpy as np
import pandas as pd
from forkangle16 import Angles
from history16 import OUT, development, load_forecasts
from impacthelper16 import candidates
from sight16 import clear


def main():
    d, h, _, _ = development()
    r, j, idx, k, _, hit, lag, prior = candidates(d, h)
    use = r[idx] < len(load_forecasts()[0])
    idx, k, hit, lag, prior = [v[use] for v in (idx, k, hit, lag, prior)]
    e, v = r[idx], j[idx]
    cache = np.load(OUT / "retaliate-local.npz")
    race = cache["race"][e, v, k]
    simultaneous = cache["answer"][e, v, k, 6:].any(1) | (race[:, 3] > 0)
    events, start, counts = np.unique(idx, return_index=True, return_counts=True)
    assert len(events) == 1549 and (np.diff(idx) >= 0).all()
    fired = np.logical_or.reduceat(prior[:, 0] > 0, start)
    fresh = ~np.logical_or.reduceat(prior.any(1) | simultaneous | (race[:, 2] > 0), start)
    multiple_fresh = fresh & (counts > 1)
    a = np.where(hit, lag, 33)
    b = np.where(race[:, 1] > 0, race[:, 1], 33)
    ally = np.minimum.reduceat(a, start)
    incoming = np.minimum.reduceat(b, start)
    assert ((ally < incoming).sum(), (incoming < ally).sum()) == (96, 48)
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[e[start]]
    age, src = cache["event"][e, v, :2].T
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")
    t = 15 - age // 8
    other = src[:, None] // 5 * 5 + (src[:, None] + np.arange(1, 6)) % 5
    live = pose[e[:, None], t[:, None], other, 5] > 0
    wrong = other[np.arange(len(e)), live.argmax(1)]
    alt = live[:, :4].any(1)
    assert np.array_equal(wrong != src, alt)

    def geometry(slot, u):
        helper = pose[e, u, k]
        target = pose[e, u, slot]
        eye = helper[:, :3].copy()
        eye[:, 2] += 64 - 18 * h[e, 15 - age // 32, k, 11]
        torso = target[:, :3].copy()
        torso[:, 2] += 45 - 14 * h[e, 15 - age // 32, slot, 11]
        yaw, pitch = np.deg2rad(helper[:, 3:5]).T
        axis = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
        vec = torso - eye
        dot = (axis * vec).sum(1) / np.linalg.norm(vec, axis=1).clip(min=1)
        aim = np.exp(-np.rad2deg(np.arccos(dot.clip(-1, 1))) / 10)
        return eye, torso, aim

    inputs = [geometry(src, t), geometry(src, t - 1), geometry(wrong, t)]
    rays = np.zeros((3, len(e)))
    for name, ix in d.iloc[e].groupby("map").indices.items():
        mesh = Angles(name, None)
        for q, (x, y, _) in enumerate(inputs):
            rays[q, ix] = clear(mesh.scene, x[ix], y[ix])
    scores = dict(
        chance=np.zeros(len(e)),
        nearest_victim=-np.linalg.norm(pose[e, t, k, :3] - pose[e, t, v, :3], axis=1),
        nearest_shooter=-np.linalg.norm(pose[e, t, k, :3] - pose[e, t, src, :3], axis=1),
    )
    for prefix, ray, (_, _, aim) in zip(["", "lag_", "wrong_"], rays, inputs, strict=True):
        scores[prefix + "aim"] = aim
        scores[prefix + "ray"] = ray
        scores[prefix + "aim_ray"] = aim * ray
        scores[prefix + "ray_then_aim"] = ray + aim
    np.testing.assert_allclose(
        np.load(OUT / "allyangle-local.npy")[use, 0, :], np.c_[rays[0], inputs[0][2], scores["aim_ray"]], atol=1e-6
    )
    for split in ["teams", "maps"]:
        z = np.load(OUT / f"allyduel-{split}-local.npz")
        for name, val in dict(e=e, k=k, idx=idx).items():
            np.testing.assert_array_equal(z[name], val)
        scores[split] = z["line"][:, 1]
    assert (multiple_fresh & (ally < incoming)).sum() == 45
    correct = a == ally.repeat(counts)
    rows = []
    for group, m in dict(
        multiple_fresh=multiple_fresh, alternative=multiple_fresh & alt[start], multiple_prior=(counts > 1) & fired
    ).items():
        y = m & (ally < incoming)
        for name, val in scores.items():
            if name.startswith("wrong_") and group != "alternative":
                continue
            best = val == np.maximum.reduceat(val, start).repeat(counts)
            ties = np.add.reduceat(best.astype(int), start)
            credit = np.add.reduceat((best & correct).astype(int), start) / ties
            rows.append(
                dict(
                    group=group,
                    rule=name,
                    opportunities=m.sum(),
                    responses=y.sum(),
                    rounds=np.unique(rd[y]).size,
                    series=d.series.iloc[e[start[y]]].nunique(),
                    ties=(ties[y] > 1).sum(),
                    sole_correct=(credit[y] * (ties[y] == 1)).sum(),
                    hits=credit[y].sum(),
                    rate=credit[y].mean(),
                    unconditional=credit[y].sum() / m.sum(),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "allytrivial.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
