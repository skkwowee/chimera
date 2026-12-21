"""Will the pair approach and will a defender approach the same site?

Bridge static local path options into the existing four-state five-second
movement model on all preplant snapshots. Aggregate uniform fractions of
candidate endpoints by side. Give more weight to players already moving.
Keep geometry and velocity when substituting an older or a teammate's yaw.
All comparisons hold out both teams, event and map for each test series.
"""

import numpy as np
import pandas as pd
from commitjoint16 import branch, data, decode, labels, summarize
from commitstrict16 import compare
from exactbridge16 import partners
from history16 import OUT, development, load_forecasts
from order16 import weights
from stagegroup16 import designs
from stagekit16 import still


def atlas(g):
    with np.load(OUT / "startatlas-local.npz") as f:
        np.testing.assert_array_equal(f["r"], g["r"])
        z = {k: f[k] for k in ("area", "now", "motion", "peer", "lag")}
    n = len(g["r"])
    room = g["live"] & (g["route"][:, 0] >= 300)
    speed = g["stride"][:, -2:].mean(1)
    area = z["area"].reshape(n, 10, 3, 3)

    def team(x):
        return x.reshape(n, 2, 5, -1).sum(2).reshape(n, -1)

    def pack(v):
        # one fraction per distance band plus two summaries per team
        q = v.mean(2) * room
        dynamic = q * (0.2 + 0.8 * speed)
        ranked = np.sort(dynamic.reshape(n, 2, 5), axis=2)
        return np.c_[team(v * room[:, :, None]), team(dynamic), ranked[:, 0, -2], ranked[:, 1, -1]]

    base = np.c_[pack(area[:, :, :, 0]), team(area[:, :, :, 1] * room[:, :, None])]

    def shift(key):
        return pack(z[key][..., 0].mean(3))

    vel = shift("motion")
    return dict(area=base, velocity=np.c_[base, vel], **{k: np.c_[base, vel, shift(k)] for k in ("now", "lag", "peer")})


def design(g):
    x, possible = summarize(g)
    return np.c_[x["full"], designs(g)["now"]].astype(float), possible


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    g, t = data()
    r = t["r"]
    y = labels(t)
    x, possible = design(g)
    features = {k: np.c_[x, v] for k, v in atlas(g).items()}
    pred = {k: np.zeros((len(r), 4)) for k in features}
    seen = np.zeros(len(r), bool)
    for it, (a, b) in enumerate(partners(d, r, n, "both", True)):
        assert not seen[b].any()
        seen[b] = True
        for k, v in features.items():
            pred[k][b] = branch(v, y, a, b, possible)[0]
        if it % 10 == 0:
            print(it, flush=True)
    assert seen.all()
    for v in pred.values():
        np.testing.assert_allclose(v.sum(1), 1)
    with np.load(OUT / "stagegroup-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        pred["stage"] = f["now"]
    np.savez(OUT / "startwave-local.npz", r=r, **pred)
    truth = np.eye(4)[y @ np.array([1, 2])]
    moving = (g["step"][:, 0, -1] > 0.25) & g["live"]
    masks = dict(
        all=r >= 0,
        early=moving[:, :5].sum(1) < 2,
        quiet=~moving.any(1),
        core=r < n,
        extra=r >= n,
        still=still(g)[:, :5].sum(1) >= 2,
    )
    rows = []
    for scope, mask in masks.items():
        frame = d.iloc[r[mask]]
        w = weights(frame)
        loss = {}
        for k, p in pred.items():
            err = p[mask] - truth[mask]
            loss[k] = np.c_[decode(err)[:, :2] ** 2, (err**2).sum(1)]
        for key, ref in [
            ("area", "stage"),
            ("velocity", "area"),
            ("now", "velocity"),
            ("now", "peer"),
            ("now", "lag"),
            ("now", "stage"),
        ]:
            for j, task in enumerate(["T", "CT", "joint"]):
                v = loss[ref][:, j] - loss[key][:, j]
                rows.append(
                    dict(
                        scope=scope,
                        task=task,
                        model=key,
                        ref=ref,
                        n=mask.sum(),
                        base=w @ loss[ref][:, j],
                        brier=w @ loss[key][:, j],
                        gain=w @ v,
                        **compare(frame, v, w),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "startwave.csv", index=False)


if __name__ == "__main__":
    main()
