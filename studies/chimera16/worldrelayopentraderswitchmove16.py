"""Test half-second movement at fixed current geometry and immediate damage forecast."""

import numpy as np
import pandas as pd
from worldrelayopentraderswitch16 import OUT, choice, collapse, degrees, sample


def main():
    d, label, lag, history, u, w, z, live, current, previous, immediate, repeat = sample(competing=True)
    row = np.arange(len(d))
    r = row[:, None]
    outcome = label.any(1)
    truth = np.c_[collapse(label), ~outcome]

    def both(a):
        return np.dstack([a, np.roll(a, 20, axis=1)])

    sent = history.max(2)
    taken = history.max(1)
    seen = (history[r, u, w] + history[r, w, u]) > 0
    base = np.dstack([z, seen, both(np.dstack([~live[r, u], sent[r, u], taken[r, u]]))])
    valid = live[r, u] & live[r, w]
    dist = np.linalg.norm(current[r, u, :3] - current[r, w, :3], axis=2)

    def aim(x):
        return np.exp(-degrees(x)[r, u, w] / 12)

    now = aim(current)

    early = immediate.any(1)
    np.testing.assert_array_equal(early, (lag > 64) & (lag < 80))
    assert not (early & outcome).any()
    print(len(d), early.sum(), (early & repeat).sum(), outcome.sum())
    x = np.dstack([base, valid * np.exp(-dist / 900), both(now * valid)])
    recent = np.maximum(history[r, u, w], history[r, w, u])
    gate = np.dstack([x, recent, valid * recent, both(now * valid * recent)])
    assert (previous[:, :, 5][live] > 0).all()
    velocity = 2 * (current[:, :, :2] - previous[:, :, :2])
    speed = np.linalg.norm(velocity, axis=2)
    unit = velocity / speed.clip(min=1e-6)[:, :, None]
    delta = current[r, w, :2] - current[r, u, :2]
    bearing = delta / np.linalg.norm(delta, axis=2).clip(min=1e-6)[:, :, None]
    scaled = valid * np.minimum(speed[r, u] / 250, 1)
    moving = np.dstack([x, both(scaled)])
    swapped = unit.copy()
    for i in row:
        for side in (0, 1):
            ids = np.flatnonzero(live[i] & (np.arange(10) // 5 == side) & (speed[i] > 1))
            swapped[i, ids] = unit[i, np.roll(ids, 1)]

    def augment(direction):
        approach = (direction[r, u] * bearing).sum(2) * scaled
        return np.dstack([moving, both(approach), both(np.abs(approach))])

    models = dict(static=x, speed=moving, swap=augment(swapped), motion=augment(unit))
    assert all(np.isfinite(a).all() for a in models.values())
    draws = np.random.default_rng(16)
    out = []
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.str.split(r"-m[0-9]+-", regex=True).str[0].str.split("-vs-")
    pair = teams.map(lambda a: "|".join(sorted(a))).to_numpy()

    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))

        boots = draws.integers(s.max() + 1, size=(3000, s.max() + 1))

        survival = choice(gate, immediate, masks)[:, 40, None]
        for model, features in models.items():
            conditional = choice(features, label, [(tr & ~early, te) for tr, te in masks])[:, :40]
            p = conditional * survival
            pairs = collapse(p)
            risk = pairs.sum(1)
            loss = -np.log(np.c_[pairs, 1 - risk][truth])
            if model == "static":
                ref = loss
            boot = np.bincount(s, loss - ref)[boots].sum(1) / np.bincount(s)[boots].sum(1)
            top = np.argsort(-pairs.max(1))[:100]
            match = collapse(label)[row, pairs.argmax(1)]
            direction = label[row, p.argmax(1)]
            good = top[match[top]]
            out.append(
                dict(
                    split=name,
                    model=model,
                    loss=loss.mean(),
                    lo=np.quantile(boot, 0.025),
                    hi=np.quantile(boot, 0.975),
                    brier=((risk - outcome) ** 2).mean(),
                    expected_pairs=pairs.max(1)[top].sum(),
                    pairs=len(good),
                    directed=direction[top].sum(),
                    early=early[top].sum(),
                    early_repeat=(early & repeat)[top].sum(),
                    late_repeat=(~early & repeat)[top].sum(),
                    absent=(lag[top] == 0).sum(),
                    late_tie=((lag >= 80) & ~repeat & ~outcome)[top].sum(),
                    wrong_pair=(outcome & ~match)[top].sum(),
                    median_ms=np.median(lag[good] - 64) * 1000 / 64,
                    coverage=len(good) / outcome.sum(),
                )
            )
    frame = pd.DataFrame(out)
    assert (frame[["pairs", "early", "late_repeat", "absent", "late_tie", "wrong_pair"]].sum(axis=1) == 100).all()
    print(frame.round(5).to_string(index=False))
    frame.to_csv(OUT / "worldrelayopentraderswitchmove16_scores.csv", index=False)


if __name__ == "__main__":
    main()
