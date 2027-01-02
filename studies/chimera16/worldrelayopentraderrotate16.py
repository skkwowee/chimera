"""Half-second landmark for CT movement after the opening death."""

import numpy as np
import pandas as pd
from worldrelayopentraderaccess16 import OUT, access, distances, logistic


def landmark():
    d, side, base, plant, route, c4, eligible, ix = access(history=True)
    with np.load(OUT / "exactgrid-local.npz") as f:
        off = np.searchsorted(f["offsets"], [-32, 0, 32])
        np.testing.assert_array_equal(f["offsets"][off], [-32, 0, 32])
        poses = f["x"][ix[:, None], off]
        present = f["present"][ix[:, None], off]
    live = poses[:, 1, :, 5] > 0
    keep = (
        eligible
        & c4.any(1)
        & ((poses[:, 2, :, 5] > 0) == live).all(1)
        & ((present.all(1) & (poses[:, 0, :, 5] > 0)) | ~live).all(1)
    )
    d = d.iloc[keep]
    side, base, plant, route, c4, poses, live = [a[keep] for a in (side, base, plant, route, c4, poses, live)]
    print("kept, plants, T opening losses", len(d), plant.sum(), side.sum())
    before = distances(d, poses[:, 0])[0]
    after = distances(d, poses[:, 2])[0]
    row = np.arange(len(d))
    carrier = c4.argmax(1)
    site = route[row, carrier].argmax(1)

    def at(z, h):
        return z[row, :, h] * live

    def ranks(z):
        return np.sort(z[:, 5:], axis=1)[:, ::-1][:, :3]

    start = at(route, site)
    end = at(after, site)
    old = at(before, site)
    order = np.argsort(-start[:, 5:], axis=1)[:, :3] + 5

    def select(a):
        return np.take_along_axis(a, order, axis=1)

    attack = np.c_[end[row, carrier], np.sort(end[:, :5], axis=1)[:, -2:], (poses[:, 2, :5, 5].sum(1) / 500)]
    static = np.c_[attack, ranks(end), ranks(at(after, 1 - site)), poses[:, 2, 5:, 5].sum(1) / 500]
    prior = select(start - old) * 5
    progress = select(end - start) * 5
    contrary = select(at(after, 1 - site) - at(route, 1 - site)) * 5
    # The carrier's original slot remains the anchor even if the bomb changes hands.
    # Vary the cyclic shift per opening independently of team and result.
    shift = np.random.default_rng(16).integers(1, 3, len(d))
    swapped = progress[row[:, None], (np.arange(3) + shift[:, None]) % 3]
    assert not np.array_equal(swapped, progress)
    arms = dict(
        history=np.c_[static, select(start), prior],
        static=static,
        motion=np.c_[static, select(start), prior, progress],
        opposite=np.c_[static, select(start), prior, contrary],
        swap=np.c_[static, select(start), prior, swapped],
    )
    return d, side, base, plant, poses, arms


def main():
    d, side, base, plant, _, arms = landmark()
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.str.split(r"-m[0-9]+-", regex=True).str[0].str.split("-vs-")
    pair = teams.map(lambda a: "|".join(sorted(a))).to_numpy()
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    rows = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))

        for task, y in [("plant", plant), ("win", d.win.to_numpy() == side)]:
            sign = 1 if task == "plant" else (2 * side.astype(float) - 1)[:, None]
            losses = {}
            for model, z in dict(**{key: np.c_[base, sign * block] for key, block in arms.items()}).items():
                pred = logistic(z[:, None, :], y[:, None], masks)[:, 0]
                loss = (pred - y) ** 2
                losses[model] = loss
                for scope, m in [("all", np.ones(len(s), bool)), ("T_loss", side), ("CT_loss", ~side)]:
                    diff = (loss - losses["history"]) * m
                    boot = np.bincount(s, diff)[draws].sum(1) / np.bincount(s, m.astype(float))[draws].sum(1)
                    rows.append(
                        dict(
                            split=name,
                            task=task,
                            model=model,
                            scope=scope,
                            n=m.sum(),
                            brier=loss[m].mean(),
                            lo=np.quantile(boot, 0.025),
                            hi=np.quantile(boot, 0.975),
                            forecast=pred[m].mean(),
                            observed=y[m].mean(),
                        )
                    )
    table = pd.DataFrame(rows)
    print(
        table[(table.scope == "all") & ((table.split == "series") | (table.model == "motion"))]
        .round(6)
        .to_string(index=False)
    )
    table.to_csv(OUT / "worldrelayopentraderrotate16_scores.csv", index=False)


if __name__ == "__main__":
    main()
