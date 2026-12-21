"""Predict any firearm injury and which side hits first within three seconds.

Pool opportunities over all directed opponent links while preserving
side and readiness. Compare direct nuisance probabilities with a sequence
of two hazards. A first hit exactly on tick 64 belongs to the first
interval. Keep simultaneous hits in the occurrence target. Ties across
sides split score mass, with mixed first sides excluded from direction
training. All anchors enter held prediction. Development only.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from commitwave16 import binary
from edgepick16 import read
from exactbridge16 import partners
from history16 import OUT, development, load_forecasts


def design(d, z):
    r = z["r"]
    n = len(r)
    x = z["state"]
    valid = z["valid"]
    near = x[:, :, 0]
    aim = x[:, :, 2]
    rev = x[:, :, 3]
    ready = x[:, :, 16]

    def pool(*cols):
        return np.stack([c.reshape(n, 2, 25).max(2) for c in cols], axis=2).reshape(n, -1)

    def mass(*cols):
        return np.stack([c.reshape(n, 2, 25).sum(2) for c in cols], axis=2).reshape(n, -1)

    time = d.seconds.to_numpy()[r] / 100
    danger = near * aim * ready
    static = np.c_[
        time,
        time**3,
        mass(valid / 25, x[:, :, 18] / 25, x[:, :, 20] / 25, x[:, :, 22] / 25),
        pool(
            near,
            aim,
            near * aim,
            aim * rev,
            danger,
            x[:, :, 7] * near,
            x[:, :, 9],
            x[:, :, 11],
            x[:, :, 11] * ready,
            x[:, :, 13],
            x[:, :, 13] * near,
            x[:, :, 13] * aim,
            x[:, :, 15] * near,
            x[:, :, 24] * near,
            x[:, :, 22] * near,
        ),
        mass(near / 5, near * aim, aim * rev, x[:, :, 9]),
    ]
    c = z["cue"]
    signals = np.c_[
        pool(
            c[:, :, 0] * near,
            c[:, :, 2] * near,
            c[:, :, 4],
            c[:, :, 6],
            c[:, :, 8],
            c[:, :, 9] * aim,
            c[:, :, 10],
            c[:, :, 11],
        ),
        mass(c[:, :, 0] / 10, c[:, :, 8] / 5),
    ]
    v = z["forward"]
    velocity = pool(
        v[:, :, 0],
        v[:, :, 1],
        v[:, :, 2],
        v[:, :, 3],
        v[:, :, 0] * aim * rev,
        v[:, :, 1] * near * aim,
        v[:, :, 1] * danger,
    )
    base = np.c_[static, velocity]
    exposure = np.c_[base, signals]

    def shifted(k):
        p = z[k]
        anyline = np.maximum(p[:, :, 0], p[:, :, 1])
        return np.c_[
            exposure,
            pool(
                p[:, :, 0],
                p[:, :, 1],
                p[:, :, 2],
                p[:, :, 3],
                p[:, :, 4],
                p[:, :, 6],
                p[:, :, 7],
                p[:, :, 8],
                anyline * danger,
            ),
            mass(anyline),
        ]

    return dict(
        static=static, motion=base, velocity=exposure, **{k: shifted(k) for k in ("side", "wrong", "axial", "lag")}
    )


def truth(t):
    y = t["y"]
    return np.c_[y[:, :25].sum(1), y[:, 25:].sum(1), t["first"] > 192]


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    z, t = read()
    r = z["r"]
    forms = design(d, z)
    y = truth(t)
    event = y[:, 2] == 0
    early = t["first"] <= 64
    known = y[:, :2].max(1) == 1
    pred = {k: np.zeros((len(r), 3)) for k in [*forms, "clock"]}
    timing = np.zeros((len(r), 2))
    for it, (a, b) in enumerate(partners(d, r, n, "both", True)):
        for k, x in forms.items():
            p = binary(x[a], event[a], x[b])
            tr = a & known
            q = binary(x[tr], y[tr, 0], x[b])
            pred[k][b] = np.c_[p * q, p * (1 - q), 1 - p]
            if k == "side":
                now = binary(x[a], early[a], x[b])
                later = a & ~early
                next_hit = binary(x[later], event[later], x[b])
                timing[b] = np.c_[now, next_hit]
                u = now + (1 - now) * next_hit
                pred["clock"][b] = np.c_[u * q, u * (1 - q), 1 - u]
        if it % 15 == 0:
            print(it, flush=True)
    for p in pred.values():
        np.testing.assert_allclose(p.sum(1), 1)
    np.savez(OUT / "edgehazard-local.npz", r=r, timing=timing, **pred)
    scopes = dict(
        all=r >= 0, core=r < n, extra=r >= n, hidden=~z["state"][:, :, 13].any(1), quiet=~z["cue"][:, :, 2].any(1)
    )
    contrasts = [("motion", "static"), ("velocity", "motion"), ("clock", "side")] + [
        ("side", k) for k in forms if k != "side"
    ]
    rows = []
    for scope, mask in scopes.items():
        f = d.iloc[r[mask]]
        w = np.ones(len(f)) / len(f)
        for task in ["event", "joint"]:

            def loss(k, task=task, mask=mask):
                residual = pred[k][mask] - y[mask]
                return residual[:, 2] ** 2 if task == "event" else (residual**2).sum(1)

            for k, ref in contrasts:
                cost = loss(k)
                v = loss(ref) - cost
                rows.append(
                    dict(
                        scope=scope,
                        task=task,
                        model=k,
                        ref=ref,
                        n=len(f),
                        hits=event[mask].sum(),
                        mean=1 - pred[k][mask, 2].mean(),
                        base=loss(ref).mean(),
                        brier=cost.mean(),
                        gain=v.mean(),
                        **compare(f, v, w),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "edgehazard.csv", index=False)


if __name__ == "__main__":
    main()
