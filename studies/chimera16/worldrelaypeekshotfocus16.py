"""Does the identity of a shared burst target predict opening-side victory?"""

import numpy as np
import pandas as pd
from worldrelaypeekshotburst16 import OUT, labels, logistic, sample


def main():
    d, s, teams, pair, u, z, age, actors, state, x, clear, theta, opponents = sample(details="pairs")
    n = len(d)
    stamps = labels(d, actors, edges=True)
    assert ((stamps < 999).any(1)).sum() == 773
    assert not ((stamps < 999) & ~opponents).any()
    shooter, b = np.where(opponents)
    r = u[shooter]
    a = actors[shooter]
    assert len(a) == n * 40
    y = stamps[shooter, b] < 999
    aim = np.exp(-theta[r, a, b] / 12)
    access = clear[r, a, b]
    near = np.exp(-np.linalg.norm(x[r, a, :3] - x[r, b, :3], axis=1) / 600)
    edge = np.c_[
        z[shooter],
        aim,
        access,
        aim * access,
        near,
        near * access,
        clear[r, b, a],
        np.exp(-theta[r, b, a] / 12),
        x[r, b, 5] / 100,
        b == d.k.to_numpy()[r],
    ]
    opening = actors // 5 == d.k.to_numpy()[u] // 5
    win = d.win.to_numpy(copy=True)

    def pool(v):
        return np.column_stack(
            [f(v[m].reshape(n, -1, v.shape[1]), axis=1) for m in [opening, ~opening] for f in [np.mean, np.max]]
        )

    direct = np.c_[state, pool(z[:, 4:])]
    actual = (stamps < 999).reshape(n, 9, 10)
    shared = actual.sum(1) >= 2
    second = np.sort(stamps.reshape(n, 9, 10), axis=1)[:, 1, :]
    side = np.arange(10) // 5 == d.k.to_numpy()[:, None] // 5
    counts = []
    for label, m in [("opener_team", opening), ("opponents", ~opening)]:
        multiple = actual.any(2)[m.reshape(n, 9)].reshape(n, -1).sum(1) >= 2
        focus = (shared & (~side if label == "opener_team" else side)).any(1)
        assert not (focus & ~multiple).any()
        for group, sel in [("single_or_none", ~multiple), ("split", multiple & ~focus), ("shared", focus)]:
            counts.append(dict(side=label, group=group, n=sel.sum(), opening_wins=win[sel].sum()))
    table = pd.DataFrame(counts)
    print(table.to_string(index=False))
    table.to_csv(OUT / "worldrelaypeekshotfocus16_counts.csv", index=False)

    def concentration(p, wrong):
        grid = np.zeros_like(stamps, float)
        if wrong:
            for k in [4, 5]:
                mask = opponents.sum(1)[shooter] == k
                ranked = p[mask].reshape(-1, k)
                shift = 1 + actors[shooter[mask]].reshape(-1, k)[:, 0] % (k - 1)
                grid[shooter[mask], b[mask]] = ranked[
                    np.arange(len(shift))[:, None], (np.arange(k) + shift[:, None]) % k
                ].ravel()
        else:
            grid[shooter, b] = p
        grid = grid.reshape(n, 9, 10)
        zero = np.prod(1 - grid, 1)
        one = zero * (grid / (1 - grid).clip(min=1e-12)).sum(1)
        return (1 - zero - one).clip(0, 1), grid.sum(2).reshape(-1, 1)

    size = s.max() + 1
    draws = np.random.default_rng(16).integers(size, size=(3000, size))
    rows = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        preds = {key: np.full(n, np.nan) for key in ["direct", "volume", "focus", "wrong"]}
        out = np.zeros((2, n, 10))
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks = [(tr & (s % 3 != h), tr & (s % 3 == h)) for h in range(3)] + [(tr, ~tr)]
            p = logistic(edge[:, None, :], y[:, None], [(l[r], g[r]) for l, g in masks])[:, 0]
            focus, volume = concentration(p, False)
            wrong, check = concentration(p, True)
            np.testing.assert_allclose(volume, check)
            out[0, te] = focus[te]
            out[1, te] = wrong[te]

            def add(v, volume=volume):
                return np.c_[direct, pool(volume), pool(v[u, actors, None]) * 10]

            designs = dict(direct=direct, volume=np.c_[direct, pool(volume)], focus=add(focus), wrong=add(wrong))
            for key, design in designs.items():
                preds[key][te] = logistic(design[:, None, :], win[:, None], [(tr, ~tr), (tr, tr)])[te, 0]

        def record(task, key, loss, ref, name=name, **stats):
            diff = loss - ref
            boot = np.bincount(s, diff, minlength=size)[draws].sum(1) / np.bincount(s, minlength=size)[draws].sum(1)
            rows.append(
                dict(
                    split=name,
                    task=task,
                    model=key,
                    brier=loss.mean(),
                    delta=diff.mean(),
                    lo=np.quantile(boot, 0.025),
                    hi=np.quantile(boot, 0.975),
                    **stats,
                )
            )

        for k, key in enumerate(["focus", "wrong"]):
            risk = out[k, u, actors]
            target = shared[u, actors]
            loss = (risk - target) ** 2
            ref = (out[1, u, actors] - target) ** 2
            top = np.argsort(-risk)[:30]
            good = top[target[top]]
            record(
                "shared",
                key,
                loss.reshape(n, 9).mean(1),
                ref.reshape(n, 9).mean(1),
                actual=target.sum(),
                expected=risk.sum(),
                correct=len(good),
                forecast=risk[top].mean(),
                coverage=len(good) / target.sum(),
                median_ms=np.median(second[u[good], actors[good]]) * 1000 / 64 if len(good) else np.nan,
            )
        for key, p in preds.items():
            record("win", key, (p - win) ** 2, (preds["volume"] - win) ** 2)
    table = pd.DataFrame(rows)
    print(table.round(7).to_string(index=False))
    table.to_csv(OUT / "worldrelaypeekshotfocus16_scores.csv", index=False)


if __name__ == "__main__":
    main()
