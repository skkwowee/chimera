"""Development only. Side-specific spacing changes around recent demo gunfire."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixscore16 import OUT, compare
from crocoiteeuclasearlesdirect16 import data, fields, folds, law, losses, path, pop, read, weave
from crocoiteeuclaserelayweight16 import predict


def designs(a, live, base):
    n = len(live)
    x = a["x"][:n, :, :, 2:5].reshape(n, 4, 2, 5, 3)
    count = live.sum(2)
    mask = live[:, :, :, None] & live[:, :, None, :] & np.triu(np.ones((5, 5), bool), 1)
    denom = mask.sum((2, 3)).clip(1)
    distance = np.linalg.norm(x[:, :, :, :, None] - x[:, :, :, None, :], axis=-1)

    def mean(v):
        return (v * mask[:, None]).sum((3, 4)) / denom[:, None]

    gap = mean(distance) / 1000
    tight = mean(np.exp(-distance / 300))
    walk = np.linalg.norm(np.diff(x, axis=1), axis=-1)
    speed = (walk * live[:, None]).sum(3) / count[:, None].clip(1) / 100
    gun = a["cues"][:n, :, :, 0].reshape(n, 32, 2, 5)
    recent = gun[:, 16:24].any((1, 3))
    old = gun[:, 8:16].any((1, 3))
    now = np.c_[base, gap[:, -1], tight[:, -1], recent, old]
    motion = np.c_[now, speed.reshape(n, -1)]

    def change(t):
        return np.stack([(gap[:, t - 1] - gap[:, t]) * 10, (tight[:, t] - tight[:, t - 1]) * 10], 2)

    z = change(3)
    prior = change(2)

    def flat(v):
        return v.reshape(n, -1)

    core = np.c_[motion, flat(z)]

    def interact(signal):
        return np.c_[core, flat(z * signal[:, :, None])]

    return dict(
        base=base,
        now=now,
        motion=motion,
        change=core,
        prior=np.c_[motion, flat(prior)],
        swap=np.c_[
            motion,
            flat(
                np.where(
                    np.random.default_rng(47).integers(2, size=int(a["r"].max()) + 1)[a["r"][:n], None, None],
                    z[:, ::-1],
                    z,
                )
            ),
        ],
        enemy=interact(recent[:, ::-1]),
        own=interact(recent),
        old=interact(old[:, ::-1]),
    ), recent.any(1)


def main():
    b, d, src, n, f = data()
    a = read("data", weave)
    y = read("price", path)["y"]
    assert np.isin(y, [0, 1]).all()
    live = f["live"].reshape(-1, 2, 5)
    obs = losses(f, 128)
    base = next(x for tag, x in fields(a, read("field", pop)) if tag == "sound")[: len(src)]
    xs, cue = designs(a, live, base)
    print(len(y), cue.sum())
    rows = []
    for k, tr, te in folds(b, src):
        vals = {}
        for tag, x in xs.items():
            p = law(x, live.sum(2), obs, tr, te)
            if tag == "base":
                np.testing.assert_allclose(p, read("direct", path)[k + "sound"], atol=1e-6)
            win = predict(x, y, tr, te, 200)
            vals[tag] = np.c_[((p - np.eye(9)[obs @ np.array([3, 1])]) ** 2).sum(1), (win - y) ** 2]
        plans = [
            ("now", "base"),
            ("motion", "now"),
            ("change", "motion"),
            ("change", "swap"),
            ("change", "prior"),
            ("enemy", "change"),
            ("enemy", "own"),
            ("enemy", "old"),
            ("enemy", "base"),
        ]
        for scope, take in [("all", y >= 0), ("recent", cue), ("quiet", ~cue)]:
            compare(rows, d, n["r"], take, 0, scope, k[:-1], vals, plans, ["counts", "win"])
        print(k, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixspread.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
