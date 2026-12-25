"""Separate objective arrival thresholds from opposing and teammate arrival margins."""

from functools import partial

import numpy as np
from worldpickroute16 import routes
from worldpickview16 import main as run


def study(full, a, b, live, distance, joint, old, peer):
    eta = distance / 230
    ct = np.sort(np.where(live[:, 5:], eta[:, 5:], 99), axis=1)
    other = live[:, None, :5] & (np.arange(10)[:, None] != np.arange(5)[None, :])
    ally = np.where(other, eta[:, None, :5], 99).min(2)
    rival = np.tanh((ally - eta) / 2)
    second = np.tanh((ct[:, 1, None] - eta) / 2)
    time = joint[:, :, :3]
    margin = joint[:, :, 3]
    motion = joint[:, :, 4:]
    np.testing.assert_allclose(margin, np.tanh((ct[:, 0, None] - eta) / 2))
    both = np.concatenate([joint, old], 2)
    team = np.concatenate([both, rival[:, :, None]], 2)
    designs = {
        "survival": full,
        "threshold": np.c_[full, time[a, b, :2]],
        "decay": np.c_[full, time[a, b, 2]],
        "time": np.c_[full, time[a, b]],
        "defender": np.c_[full, margin[a, b]],
        "nav": np.c_[full, joint[a, b, :4]],
        "second": np.c_[full, time[a, b], second[a, b]],
        "approach": np.c_[full, time[a, b], motion[a, b]],
        "joint": np.c_[full, joint[a, b]],
        "prior": np.c_[full, joint[a, b, :4], old[a, b]],
        "both": np.c_[full, both[a, b]],
        "team": np.c_[full, team[a, b]],
        "wrong": np.c_[full, both[a, b], rival[a, peer[a, b]]],
    }
    tests = [(key, "survival") for key in designs if key != "survival"] + [
        ("time", "threshold"),
        ("nav", "time"),
        ("nav", "second"),
        ("joint", "approach"),
        ("both", "prior"),
        ("both", "joint"),
        ("team", "both"),
        ("team", "wrong"),
    ]
    return designs, joint, tests


if __name__ == "__main__":
    run(partial(routes, study=study), "worldpicktime16", matched=True)
