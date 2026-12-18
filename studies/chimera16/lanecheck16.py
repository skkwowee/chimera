"""Run through cuechoice16.py --check. Test yaw alignment against rotated and projected directions."""

import numpy as np
from retaliatescore16 import evaluate


def test(d, pre, base, common, pack, r, i, j, k, delta, u, eligible, fired, angles, yaw, post, t, view):
    a = np.arange(len(r))
    heading = angles[:, 2]
    unit = np.stack([np.cos(np.deg2rad(heading)), np.sin(np.deg2rad(heading))], 1)

    def bearing(v):
        return np.degrees(np.arctan2(v[..., 1], v[..., 0]))

    def wrap(z):
        return (z + 180) % 360 - 180

    def turn(degrees):
        err = abs(wrap(degrees[:, None] - yaw))
        return (err[:, 1] - err[:, 3]).clip(-90, 90) / 90

    actual = turn(heading)
    np.testing.assert_allclose(actual, post[:, 2] / 90)
    features = dict(parallel=actual)
    # A linear fit reverses the sign for 180 degrees, so use non-collinear offsets.
    for shift in (30, 60, 90, -30, -60):
        features[f"offset{shift}"] = turn(heading + shift)
    for depth in (400, 800, 1600):
        features[f"project{depth}"] = turn(bearing(delta[a, k, :2] + depth * unit))
    enemies = (np.arange(10) // 5 != i[:, None] // 5) & (u[:, :, 0] > 0)
    error = abs(wrap(bearing(u[:, :, 1:3] - u[a, k, None, 1:3]) - heading[:, None]))
    target = np.where(enemies, error, np.inf).argmin(1)
    assert enemies[a, target].all()
    features["enemy"] = turn(bearing(delta[a, target]))
    features["different"] = actual * (target != j)
    features["same"] = actual * (target == j)
    g = view[r, t, k, :] & enemies
    l = view[r, t, i, :] & enemies
    shared = (g & l).any(1)
    features["shared"] = shared * actual
    features["distinct"] = (~shared & g.any(1) & l.any(1)) * actual
    features["no_common"] = ~shared * actual
    other = eligible & ~fired
    paired = other.any(1)
    features["paired"] = actual * paired
    for seed in range(3):
        rank = np.random.default_rng(16 + seed).random(other.shape)
        alt = np.where(other, rank, np.inf).argmin(1)
        features[f"shuffle{seed}"] = paired * turn(u[a, alt, 4])
    # Avoid counting a listener repeatedly within one forecast.
    count = np.zeros((len(d), 10))
    np.add.at(count, (r, i), 1)
    features["per_listener"] = actual / count[r, i]
    features["bounded"] = actual.clip(-0.25, 0.25)
    projected = features["project800"]
    features["project_once"] = projected / count[r, i]
    features["project_multi"] = projected * (count[r, i] > 1)
    conflict = abs(wrap(bearing(delta[a, k, :2] + 800 * unit) - angles[:, 0])) >= 45
    features["project_conflict"] = projected * conflict
    features["project_agree"] = projected * ~conflict
    models = dict(base=base, common=common)
    for name, value in features.items():
        models[name] = np.c_[common, pack(value)]
    evaluate(d, models, pre, np.bincount(r, minlength=len(d)) > 0, "lanecheck.csv", sensitivity=True)

    signed = wrap(yaw[:, 3] - yaw[:, 1]) / 90
    prior = wrap(yaw[:, 1] - yaw[:, 0]) / 90
    both = np.c_[common, pack(signed, abs(signed), prior, abs(prior), count[r, i] > 1)]
    controls = dict(base=common, common=both)
    for name in (
        "parallel",
        "project800",
        "project_once",
        "project_conflict",
        "project_agree",
        "offset-30",
        "offset30",
    ):
        controls[name] = np.c_[both, pack(features[name])]
    evaluate(d, controls, pre, np.bincount(r, minlength=len(d)) > 0, "laneturn.csv", sensitivity=True)
