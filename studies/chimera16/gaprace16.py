"""Both quiet. Side-specific first firearm damage within three seconds.
Simultaneous hits and no damage count as neither. Spectator features only.
Projected rays freeze at static collisions and ignore future utility.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from duocall16 import fit
from history16 import OUT, development, folds, load_forecasts


def design(h, parts=None, extended=None):
    fire = np.load(OUT / "fireclock-local.npz")["counts"]
    alive = h[:, -1, :, 5] > 0
    r = np.flatnonzero((alive.reshape(-1, 2, 5).sum(2) >= 2).all(1) & ~fire[:, -1].any(1))
    x = h[r, -1]
    live = alive[r]
    side = np.arange(10) // 5
    valid = live[:, :, None] & live[:, None, :] & (side[:, None] != side)
    aim = np.exp(-degrees(x) / 15)
    near = np.exp(-np.linalg.norm(x[:, None, :, :3] - x[:, :, None, :3], axis=3) / 800)
    motion = (x[:, :, :2] - h[r, -2, :, :2]) / 125
    speed = np.linalg.norm(motion, axis=2)
    delta = x[:, None, :, :2] - x[:, :, None, :2]
    closing = (motion[:, :, None] * delta).sum(3) / np.linalg.norm(delta, axis=3).clip(min=1)
    view = np.load(OUT / "pastview-local.npz")
    smoke = view["smoke"][r, -1]
    seen = view["possible"][r, -1]
    static = np.load(OUT / "sight-local.npy", mmap_mode="r")[r, -1, :, :, 0] & valid
    rays = np.load(OUT / "projectray-local.npy", mmap_mode="r")[r]
    steps = np.load(OUT / "demosound-local.npz")["events"][r, -1, :, 1, 0]

    def pool(*vs):
        return np.stack([(v * valid).reshape(len(r), 2, -1).max(-1) for v in vs], axis=-1)

    def utility(ray):
        return pool(ray, ray * aim, ray * near, ray * aim * (~smoke))

    def gap(ray):
        # For shooter i, all opposing observers except candidate victim j.
        back = ray.transpose(0, 2, 1)
        alone = back.sum(2, keepdims=True) == back.astype(int)
        return pool(ray * alone, ray * alone * aim, ray * alone * aim * (~smoke))

    agg = np.stack(
        [
            (v * live).reshape(len(r), 2, 5).sum(-1)
            for v in (live, x[:, :, 5] / 500, x[:, :, 7] / 25000, speed / 5, steps / 5)
        ],
        axis=-1,
    )

    def combine(*blocks):
        both = np.concatenate(blocks, axis=-1)
        return np.concatenate(
            [np.broadcast_to(np.arange(2)[None, :, None], (len(r), 2, 1)), both, both[:, ::-1]], axis=2
        ).reshape(len(r) * 2, -1)

    base = [
        agg,
        pool(near, aim, near * aim, near * closing, seen, seen * aim, smoke * aim),
        utility(static),
        gap(static),
    ]
    models = dict(state=combine(*base))
    for k, key in enumerate(["forward", "reverse"]):
        short, long = rays[:, :, :, k, 0] & valid, rays[:, :, :, k, 1] & valid
        blocks = [*base, utility(short), utility(long)]
        models[key] = combine(*blocks)
        models[key + "_gap"] = combine(*blocks, gap(short), gap(long))
    if extended is not None:
        assert extended.shape == rays.shape
        for direction, name in enumerate(("long", "back")):
            models[name] = combine(
                *base,
                *(utility(rays[:, :, :, 0, t] & valid) for t in range(2)),
                *(utility(extended[:, :, :, direction, t] & valid) for t in range(2)),
            )
    if parts is not None:
        assert parts.shape == rays.shape + (2,)
        for k, prefix in enumerate(["", "reverse_"]):
            for j, role in enumerate(["eye", "torso"]):
                models[prefix + role] = combine(*base, *(utility(parts[:, :, :, k, t, j] & valid) for t in range(2)))
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]
    tick = np.where((gun > 0) & (gun <= 192), gun, 193).reshape(len(r), 2, -1).min(2)
    return r, models, tick


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, models, tick = design(h)
    y = tick < tick[:, ::-1]
    test = r < n
    assert test.sum() == 8854
    rows = []
    for split in ("teams", "maps"):
        pred = {k: np.full(len(r) * 2, np.nan) for k in models}
        for _, _, tr, te in folds(d, split == "maps"):
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            a, b = np.isin(r, tr).repeat(2), np.isin(r, te).repeat(2)
            if not b.any():
                continue
            for k, x in models.items():
                pred[k][b] = fit(x, y.ravel(), a, b)
        assert all(np.array_equal(np.isfinite(p), test.repeat(2)) for p in pred.values())
        p = {k: v.reshape(-1, 2)[test] for k, v in pred.items()}
        np.savez(OUT / f"gaprace-{split}-local.npz", r=r[test], **p)
        for key, ctrl in [
            ("forward", "state"),
            ("reverse", "state"),
            ("forward", "reverse"),
            ("forward_gap", "forward"),
            ("reverse_gap", "reverse"),
            ("forward_gap", "state"),
        ]:
            diff = ((p[ctrl] - y[test]) ** 2 - (p[key] - y[test]) ** 2).mean(1)
            by = pd.Series(diff).groupby(d.series.to_numpy()[r[test]]).agg(["sum", "size"])
            assert len(by) == 16
            draw = by.to_numpy()[np.random.default_rng(16).integers(16, size=(5000, 16))].sum(1)
            lo, hi = np.quantile(draw[:, 0] / draw[:, 1], [0.025, 0.975])
            for k in [key, ctrl]:
                scores = p[k]
                top = np.argsort(-scores.max(1), kind="stable")[:400]
                pick = scores.argmax(1)[top]
                hit = y[test][top, pick]
                lead = tick[test][top, pick][hit] / 64
                rows.append(
                    dict(
                        split=split,
                        model=key,
                        control=ctrl,
                        scored=k,
                        brier=np.mean((scores - y[test]) ** 2),
                        gain=diff.mean(),
                        lower=lo,
                        upper=hi,
                        improved=(by["sum"] > 0).sum(),
                        calls=len(top),
                        hits=hit.sum(),
                        false_calls=(~hit).sum(),
                        forecast=scores[top, pick].mean(),
                        lead=np.median(lead),
                        timely=(lead >= 0.5).sum(),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gaprace.csv", index=False)
    print(out[out.model == out.scored].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
