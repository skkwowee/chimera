"""Competing follow-ups at four 5v4 landmarks.

Each scene has 40 directed opposing edges grouped by who can finish
the second kill. Order is original killer, teammate of the killer,
trade on that killer, equalizer elsewhere, no qualifying next death.
Fit the same model across landmarks for the two fixed deadlines.
Conditional outcomes are never used to select a prediction landmark.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from fusehunt16 import fit
from fuserisk16 import sets
from gapdouble16 import setup
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts


def read():
    with np.load(OUT / "exactfield-local.npz") as z:
        return dict(z)


def design(t):
    r, x, old, k, age, e, i, j, options = [t[key] for key in ("r", "now", "past", "k", "age", "e", "i", "j", "options")]
    idx = np.arange(len(r))
    tag = t["tags"]
    live = x[:, :, 5] > 0
    assert (live.sum(1) == 9).all()
    category = np.select([i == k[e], i // 5 == k[e] // 5, j == k[e]], [0, 1, 2], default=3)
    group = 4 * e + category
    np.testing.assert_array_equal(np.bincount(group).reshape(-1, 4), np.tile([4, 16, 4, 16], (len(r), 1)))
    label = np.zeros((len(r) * 4, 2), float)
    edge = (i == tag[e, 0]) & (j == tag[e, 1])
    assert edge.sum() == (tag[:, 0] >= 0).sum()
    for col, end in enumerate((128, 320)):
        label[group[edge & (tag[e, 2] <= end)], col] = 1

    def pool(v, avg=False):
        if avg:
            return np.bincount(group, v) / np.bincount(group)
        out = np.full(len(r) * 4, -np.inf)
        np.maximum.at(out, group, v)
        return out

    def block(*args):
        return np.column_stack([pool(a) for a in args])

    common = np.c_[
        np.tile(np.eye(4), (len(r), 1)), np.repeat(np.c_[age, t["clock"], k < 5, x[:, :, 13].max(1)], 4, axis=0)
    ]
    role = np.c_[common, *[pool(v, True) for p in (i, j) for v in (x[e, p, 5], x[e, p, 6], x[e, p, 7])]]
    dist = np.linalg.norm(x[e, i, :3] - x[e, j, :3], axis=1)
    near = np.exp(-dist / 700)
    wall = t["wall"][e, i, j]
    smoke = t["smoke"][e, i, j]
    los = wall & ~smoke
    cues = np.log1p(t["cues"][:, 0])
    emit = block(*[cues[e, p, c] * near for p in (i, j) for c in range(4)])
    activity = np.c_[role, emit]
    state = np.c_[activity, block(near, los, near * los, wall & smoke), pool(near, True)]
    # Keep health and event cues fixed when replacing poses.
    opening = np.flatnonzero(age == 0)[t["g"]]
    np.testing.assert_array_equal(r[opening], r)
    fresh = x.copy()
    fresh[:, :, 3:5] = x[opening, :, 3:5]
    stale = degrees(fresh)
    peer = rotate(live)
    fresh[:, :, 3:5] = x[idx[:, None], peer, 3:5]
    swapped = degrees(fresh)
    theta = t["angle"]

    def aiming(angle):
        aim = np.exp(-angle[e, i, j] / 16)
        back = np.exp(-angle[e, j, i] / 16)
        ready = (x[e, i, 8] > 0) & (x[e, i, 9] == 0)
        possible = aim * los
        return block(
            near * aim,
            near * back,
            possible,
            back * los,
            possible * ready,
            possible * t["flash"][e, j],
            possible * t["flash"][e, i],
            possible * cues[e, i, 0],
        )

    def projected(z):
        q = options[:, z]
        opening = q.any((1, 2)) & ~wall
        return block(
            opening,
            opening * np.exp(-theta[e, i, j] / 20),
            ~wall & q[:, 0].any(1),
            ~wall & q[:, :, 0].any(1),
            ~wall & q[:, :, 1].any(1),
        )

    aim = aiming(theta)
    full = np.c_[state, aim, projected(0)]
    frozen = full.reshape(len(r), 4, -1)[opening].reshape(len(r) * 4, -1)
    prev = old.copy()
    prev[:, :, 5] = x[:, :, 5]
    trend = block(
        (np.exp(-theta[e, i, j] / 20) - np.exp(-degrees(prev)[e, i, j] / 20)) * near,
        np.linalg.norm(x[e, i, :3] - old[e, i, :3], axis=1) * near,
        np.linalg.norm(x[e, j, :3] - old[e, j, :3], axis=1) * near,
    )
    forms = dict(
        roster=role,
        action=activity,
        place=state,
        aim=np.c_[state, aim],
        full=full,
        backward=np.c_[state, aim, projected(1)],
        other=np.c_[state, aim, projected(2)],
        frozen_aim=np.c_[state, aiming(stale), projected(0)],
        peer_aim=np.c_[state, aiming(swapped), projected(0)],
        opening=np.c_[activity, frozen[:, activity.shape[1] :]],
        trend=np.c_[full, trend],
    )
    return forms, label


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    t = read()
    r = t["r"]
    forms, label = design(t)
    g = np.repeat(np.arange(len(r)), 4)
    target = label.reshape(-1, 4, 2)
    truth = np.concatenate((target, 1 - target.sum(1, keepdims=True)), axis=1)
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        p = {key: np.full(truth.shape, np.nan) for key in forms}
        for a, b in sets(d, n, r, split):
            for key, v in forms.items():
                q = fit(v, label, g, a, b).reshape(-1, 4, 2)
                p[key][b] = np.concatenate((q, 1 - q.sum(1, keepdims=True)), axis=1)
        assert all(np.isfinite(v[use]).all() for v in p.values())
        np.savez_compressed(
            OUT / f"exactrole-{split}-local.npz",
            r=r[use],
            age=t["age"][use],
            tick=t["tick"][use],
            truth=truth[use],
            **{k: v[use] for k, v in p.items()},
        )
        for scope, subset in (
            ("all", use),
            ("at_kill", t["age"] == 0),
            ("half", t["age"] == 32),
            ("second", t["age"] == 64),
            ("quiet", t["age"] >= 32),
        ):
            m = use & subset
            if scope == "quiet":
                m &= ~t["cues"][:, 0, :, 0].any(1)
            diff = setup(d, r[m])
            for col, horizon in enumerate((2, 5)):
                errors = {key: v[m, :, col] - truth[m, :, col] for key, v in p.items()}
                for task in ("roles", "net"):
                    loss = {
                        k: (u**2).sum(1) if task == "roles" else (u[:, :2].sum(1) - u[:, 2:4].sum(1)) ** 2
                        for k, u in errors.items()
                    }
                    for key, v in loss.items():
                        rows.append(
                            dict(
                                split=split,
                                scope=scope,
                                seconds=horizon,
                                task=task,
                                model=key,
                                n=m.sum(),
                                loss=v.mean(),
                                **diff(v - loss["full"]),
                            )
                        )
        print(split, flush=True)
    report = pd.DataFrame(rows)
    report.round(8).to_csv(OUT / "exactrole.csv", index=False)
    print(
        report.query("scope=='half' and task=='roles' and seconds==2 and split=='maps'").round(6).to_string(index=False)
    )


if __name__ == "__main__":
    main()
