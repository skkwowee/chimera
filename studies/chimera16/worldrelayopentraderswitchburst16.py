"""Test player shot recency and repeated fire in the immediate damage model."""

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
    moving = np.dstack([x, both(valid * np.minimum(speed[r, u] / 250, 1))])
    with np.load(OUT / "exactgrid-local.npz") as f:
        idx = pd.Index(f["r"]).get_indexer(d.kill_row)
        assert (idx >= 0).all()
        t = f["tick"][idx]
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    cues = np.zeros((len(d), 10, 4))
    for j, (key, start) in enumerate(zip(d.kill_row, t)):
        lo, hi = np.searchsorted(e[:, 0], [key, key + 1])
        _, stamp, src, _, gun, kind, _ = e[lo:hi].T
        ok = (kind == 2) & (gun == 1) & (stamp > start) & (stamp <= start + 64)
        for i in np.flatnonzero(live[j]):
            shots = np.unique(stamp[ok & (src == i)])
            if not len(shots):
                continue
            age = start + 64 - shots[-1]
            weight = np.exp(-age / 8)
            cues[j, i, :2] = weight, np.exp(-age / 32)
            if len(shots) >= 2 and shots[-1] - shots[-2] <= 12:
                interval = shots[-1] - shots[-2]
                cues[j, i, 2] = np.exp(-age / interval)
                if len(shots) >= 3 and abs(shots[-2] - shots[-3] - interval) <= 1:
                    cues[j, i, 3] = weight
    rotated = cues.copy()
    for i in row:
        for side in (0, 1):
            ids = np.flatnonzero(live[i] & (np.arange(10) // 5 == side))
            rotated[i, ids] = cues[i, np.roll(ids, 1)]
    print((cues > 0).sum((0, 1)))

    def augment(a):
        actor = a[r, u] * valid[:, :, None]
        return np.dstack([gate, both(actor), both(actor * now[:, :, None])])

    models = dict(speed=gate, recency=augment(cues[:, :, :2]), swap=augment(rotated), burst=augment(cues))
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

        conditional = choice(moving, label, [(tr & ~early, te) for tr, te in masks])[:, :40]
        for model, features in models.items():
            pred = choice(features, immediate, masks)
            survival = pred[:, 40, None]
            immediate_loss = -(np.c_[immediate, ~early] * np.log(pred)).sum(1)
            p = conditional * survival
            pairs = collapse(p)
            risk = pairs.sum(1)
            loss = -np.log(np.c_[pairs, 1 - risk][truth])
            if model == "speed":
                ref = loss
                base_loss = immediate_loss
            boot = np.bincount(s, loss - ref)[boots].sum(1) / np.bincount(s)[boots].sum(1)
            delta = np.bincount(s, immediate_loss - base_loss)[boots].sum(1) / np.bincount(s)[boots].sum(1)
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
                    immediate_loss=immediate_loss.mean(),
                    immediate_lo=np.quantile(delta, 0.025),
                    immediate_hi=np.quantile(delta, 0.975),
                    immediate_brier=((1 - survival[:, 0] - early) ** 2).mean(),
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
    frame.to_csv(OUT / "worldrelayopentraderswitchburst16_scores.csv", index=False)


if __name__ == "__main__":
    main()
