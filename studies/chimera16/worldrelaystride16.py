"""Separate spectator step emissions from movement and emitter identity."""

import numpy as np
import pandas as pd
from worldpreaim16 import fit
from worldrelayfield16 import OUT, context, observations


def features(bank, x, i, j, line, proj, angle, fire, pos):
    base = context(bank, x, i, j, line, proj, angle, fire)["split"]
    n = len(x)
    slots = np.arange(10)
    free = (slots != i[:, None]) & (slots != j[:, None])
    ids = np.where(free)[1].reshape(n, 2, 4)
    u = np.arange(n)[:, None, None]
    assert (ids // 5 == np.arange(2)[None, :, None]).all()

    def speed(a, b, ticks):
        return np.linalg.norm(pos[:, b, :, :2] - pos[:, a, :, :2], axis=2) * 64 / ticks

    v = np.stack([speed(0, 1, 32), speed(1, 5, 32), speed(1, 3, 16), speed(3, 4, 8), speed(4, 5, 8)], axis=2)[u, ids]
    step = fire[:, :, 1][u, ids]

    def summarize(z):
        return np.c_[z.mean((1, 2)), z.max((1, 2)), (z > 140).mean((1, 2))]

    motion = np.c_[base, summarize(v) / np.array([250] * 10 + [1] * 5)]
    # Minimum total squared speed mismatch over three perfect pairings on each team.
    perms = np.array([[1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]])
    cost = np.square(v[:, :, :, None, :] - v[:, :, perms.T, :]).sum((2, 4))
    match = perms[cost.argmin(2)]
    swapped = np.take_along_axis(step, match, axis=2)
    np.testing.assert_array_equal(swapped.sum(2), step.sum(2))
    changed = swapped != step
    gap = abs(v - np.take_along_axis(v, match[:, :, :, None], axis=2))
    strict = np.where(gap.max(3) <= 40, swapped, step)
    np.testing.assert_array_equal(strict.sum(2), step.sum(2))
    print(
        "strict changed clocks, slots, speed mismatch",
        (strict != step).any((1, 2)).sum(),
        (strict != step).sum(),
        gap[strict != step].mean(0),
    )
    print(
        "changed clocks, changed slots, abs speed mismatch",
        changed.any((1, 2)).sum(),
        changed.sum(),
        gap[changed].mean(0),
    )
    opp = slots[:, None] // 5 != slots[None, :] // 5
    dist = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
    sight = np.maximum(line, proj[:, :2].max(1))
    aim = np.exp(-angle / 16)
    pressure = np.stack(
        [
            (opp * np.exp(-dist / 600)).max(2),
            (opp * sight).max(2),
            (opp * sight * aim).max(2),
            (opp * sight * aim).max(1),
        ],
        axis=2,
    )[u, ids]

    def bind(w):
        return (pressure * w[:, :, :, None]).max((1, 2))

    frac = step.mean((1, 2))
    count = np.c_[motion, frac]
    moving = np.c_[count, bind(v[:, :, :, -1] / 250), bind(v[:, :, :, 1] / 250)]
    return dict(
        base=base,
        steps=np.c_[base, frac],
        motion=motion,
        count=count,
        moving=moving,
        identity=np.c_[moving, bind(step)],
        swap=np.c_[moving, bind(swapped)],
        strict=np.c_[moving, bind(strict)],
    )


def run():
    d, bank, lag, pair, _ = observations(range_grid=True, field=features, history=True)
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.pair.str.split("|", regex=False)
    _, index, count = np.unique(d.key, return_inverse=True, return_counts=True)
    weights = 1 / count[index]
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def boot(v):
        return np.bincount(s, weights=v)[sample].sum(1)

    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", d.pair.to_numpy())]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))
        for task, y in [
            ("other", ~pair & (lag <= 192)),
            ("quiet", lag > 192),
            ("wide", pair & (lag >= 16) & (lag <= 192)),
        ]:
            preds = {k: fit(x, y, None, s, masks=masks, sample_weight=weights) for k, x in bank.items()}
            for name, ref in [
                ("steps", "base"),
                ("motion", "base"),
                ("count", "motion"),
                ("moving", "count"),
                ("identity", "moving"),
                ("identity", "swap"),
                ("identity", "strict"),
            ]:
                loss = (preds[name] - y) ** 2
                delta = loss - (preds[ref] - y) ** 2
                lo, hi = np.quantile(boot(weights * delta) / boot(weights), [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        model=name,
                        ref=ref,
                        brier=np.average(loss, weights=weights),
                        delta=np.average(delta, weights=weights),
                        low=lo,
                        high=hi,
                    )
                )
    df = pd.DataFrame(rows)
    old = pd.read_csv(OUT / "worldrelayabstain16_scores.csv")
    np.testing.assert_allclose(
        df[(df.task == "other") & (df.model == "steps")].brier, old[old.model == "step"].brier, atol=1e-7
    )
    print(df[(df.task == "other") | (df.split == "series")].to_string(index=False))
    df.to_csv(OUT / "worldrelaystride16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
