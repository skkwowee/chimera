"""Half-second actions after teammate movement and fire. Development only.
Select the nearest surviving-at-origin ally and a different ally at that
same origin. Require two eligible allies. Never use cutoff survival for
fire selection. Brake is conditional on surviving the half second.
"""

import numpy as np
import pandas as pd
from firstrike16 import angles
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights


def design(d, h):
    x = h[:, -2]
    live = x[:, :, 5] > 0
    same = np.arange(10)[:, None] // 5 == np.arange(10) // 5
    ally = live[:, None, :] & same & ~np.eye(10, dtype=bool)
    enemy = live[:, None, :] & ~same
    dist, aim = angles(x)
    order = np.argsort(np.where(ally, dist, np.inf), axis=2)
    r, i = np.where(live & (ally.sum(2) >= 2))
    j, k = order[r, i, :2].T
    assert (live[r, j] & live[r, k] & (i != j) & (j != k)).all()
    sight = np.load(OUT / "pastview-local.npz")["possible"][:, -2] & enemy
    fire = np.load(OUT / "fireclock-local.npz")["counts"] > 0
    steps = np.load(OUT / "demosound-local.npz")["events"][:, 6, :, 1, 0] > 0
    move = np.linalg.norm(np.diff(h[:, -4:, :, :2], axis=1), axis=3)
    old, pace, end = move.transpose(1, 0, 2)
    shot = fire[:, 2]
    enemyfire = (~same & shot[:, None, :]).any(2)
    near = np.where(enemy, dist, np.inf).min(2)
    speed = pace / 120
    action = np.stack(
        [
            speed,
            old / 120,
            (old >= 60) & (pace < 30),
            shot,
            steps,
            sight.any(2),
            sight.any(1),
            (h[:, -3, :, 5] - x[:, :, 5]) / 100,
        ],
        axis=2,
    )
    team = (action[r] * ally[r, i, :, None]).sum(1) / 4
    focus = (aim * enemy).max(2)
    own = np.c_[
        np.ones(len(r)),
        i // 5,
        x[r, i, 5] / 100,
        x[r, i, 7] / 5000,
        d.seconds.to_numpy()[r] / 100,
        x[r, i, 13],
        action[r, i],
        speed[r, i] ** 2,
        fire[r, :2, i].any(1),
        focus[r, i],
        focus[r, i] ** 2,
        np.exp(-near[r, i] / 1000),
        enemyfire[r, i],
        (enemy[r, i] & shot[r]).any(1),
        ally[r, i].sum(1) / 4,
        enemy[r, i].sum(1) / 5,
        np.exp(-dist[r, i, j] / 500),
        np.exp(-dist[r, i, k] / 500),
    ]

    def partner(p):
        a = action[r, p]
        return np.c_[a, a * enemyfire[r, i, None], a * speed[r, i, None], (sight[r, p] & sight[r, i]).any(1)]

    common = np.c_[own, team, team * enemyfire[r, i, None], team * speed[r, i, None]]
    designs = dict(own=own, team=common, nearest=np.c_[common, partner(j)], second=np.c_[common, partner(k)])
    tasks = dict(fire=(~shot[r, i], fire[r, 3, i]), brake=((pace[r, i] >= 60) & (h[r, -1, i, 5] > 0), end[r, i] < 30))
    return r, i, designs, tasks, enemyfire[r, i]


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    r, i, designs, tasks, cue = design(d, h)
    rows = []
    for task, (mask, label) in tasks.items():
        ix = np.flatnonzero(mask)
        rr = r[ix]
        y = label[ix].astype(float)
        scored = rr < n
        assert np.array_equal(scored, np.arange(len(rr)) < scored.sum())
        for split in ("teams", "maps"):
            pred = {}
            for key, z in designs.items():
                x = z[ix].astype(float)
                p = pred[key] = np.full(scored.sum(), np.nan)
                for _, _, tr, te in folds(d, split == "maps"):
                    train = np.isin(rr, tr)
                    test = np.flatnonzero(np.isin(rr, te))
                    if not len(test):
                        continue
                    assert not train[test].any() and np.isnan(p[test]).all()
                    a = x[train]
                    reg = 20 * np.eye(a.shape[1])
                    reg[0, 0] = 0
                    coef = np.linalg.solve(a.T @ a + reg, a.T @ y[train])
                    p[test] = np.clip(x[test] @ coef, 0, 1)
                assert np.isfinite(p).all()
            np.savez(OUT / f"partnerpolicy-{task}-{split}-local.npz", r=rr[scored], i=i[ix][scored], **pred)
            for scope, sub in dict(all=scored, fire=scored & cue[ix], quiet=scored & ~cue[ix]).items():
                frame = dev.iloc[rr[sub]].reset_index(drop=True)
                w = weights(frame)
                loss = {k: (y[sub] - p[sub[scored]]) ** 2 for k, p in pred.items()}
                for key, ref in [("team", "own"), ("nearest", "team"), ("nearest", "second")]:
                    rows.append(
                        dict(
                            task=task,
                            split=split,
                            scope=scope,
                            model=key,
                            reference=ref,
                            players=sub.sum(),
                            rate=w @ y[sub],
                            brier=w @ loss[key],
                            **interval(frame, w, loss[ref] - loss[key]),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "partnerpolicy.csv", index=False)
    print(out[out.scope == "fire"].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
