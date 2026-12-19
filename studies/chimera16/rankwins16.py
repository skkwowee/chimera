"""Does the opening gear of a specific listener or step emitter help explain subsequent yaw and round result?"""

import numpy as np
from history16 import OUT, development
from retaliatescore16 import evaluate
from routeeconomy16 import features
from social16 import peer_index


def main():
    d, h, _, _ = development()
    state, pre = features(d, h)
    f = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[:, 0, :, 2].astype(float)
    means = f.reshape(-1, 2, 5).mean(2)
    relative = (f - np.repeat(means, 5, axis=1)) / 1000
    with np.load(OUT / "pulsefeatures-local.npz") as z:
        core = z["core"]
        r, p = np.where(core[:, :, 2] > 0)
        i = p // 5
        j = (1 - i // 5) * 5 + p % 5
        before = z["before"][r, p, 1]
        after = z["actual"][r, p, 1]
        alt = z["bearing"][r, p, 1]
    live = h[:, -1, :, 5] > 0
    peer = peer_index(live)
    pi, pj = peer[r, i], peer[r, j]
    assert live[r, i].all() and live[r, j].all()
    a = relative[r, i]
    b = relative[r, j]

    def pack(*args):
        v = np.zeros((len(d), len(args)))
        np.add.at(v, r, np.column_stack(args) * np.where(i < 5, 1.0, -1.0)[:, None])
        return v

    counts = np.zeros((len(d), 10))
    np.add.at(counts, (r, i), 1)
    diff = (means[:, 0] - means[:, 1]) / 1000
    base = np.c_[
        state["clock_linear"],
        diff,
        diff >= 1,
        diff <= -1,
        pack(np.ones(len(r)), core[r, p, 3], core[r, p, 5], before, a, b),
    ]
    common = np.c_[base, pack(after)]
    models = dict(base=base, common=common)
    for key, v in dict(
        listener=a * after,
        source=b * after,
        prior=a * before,
        other=a * alt,
        once=a * after / counts[r, i],
        assigned=(pi != i) * a * after,
        rotated=(pi != i) * relative[r, pi] * after,
        source_assigned=(pj != j) * b * after,
        source_rotated=(pj != j) * relative[r, pj] * after,
        stake=(a - b) * after,
    ).items():
        models[key] = np.c_[common, pack(v)]
    evaluate(d, models, pre, np.bincount(r, minlength=len(d)) > 0, "rankwins.csv", sensitivity=True)


if __name__ == "__main__":
    main()
