"""Forecast each living player's next three seconds during a retake.

Pool players over seven postplant clocks without player identifiers.
Every output is a separate Bernoulli forecast. A player may fire and
move and subsequently die in the same window. Intervals resample series
with predictions fixed. All movement and sound controls hold current
survival and pose fixed. Development spectators only.
"""

import numpy as np
import pandas as pd
from fuserisk16 import sets
from gapdouble16 import setup
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts
from scipy.optimize import minimize
from scipy.special import expit

TASKS = ("death", "hurt", "shoot", "close", "leave")


def multi(x, y, z, penalty=25):
    """Ridge logistic fits with one vectorized optimizer, unpenalized intercepts."""
    mu = x.mean(0)
    sd = x.std(0).clip(min=1e-6)
    design = np.ascontiguousarray(np.c_[np.ones(len(x)), (x - mu) / sd], dtype=float)
    yy = y.astype(float)
    shape = (design.shape[1], yy.shape[1])

    def loss(b):
        coef = b.reshape(shape)
        logits = design @ coef
        v = np.logaddexp(0, logits).sum() - (yy * logits).sum() + 0.5 * penalty * (coef[1:] ** 2).sum()
        g = design.T @ (expit(logits) - yy)
        g[1:] += penalty * coef[1:]
        return v, g.ravel()

    fit = minimize(loss, np.zeros(np.prod(shape)), jac=True, method="L-BFGS-B", options=dict(ftol=1e-9, maxiter=250))
    assert fit.success, fit.message
    return expit(np.c_[np.ones(len(z)), (z - mu) / sd] @ fit.x.reshape(shape))


def features():
    with np.load(OUT / "fusepulse-local.npz") as z:
        r, tick, age, x, live, marker, cue, line, route, wall, smoke, angle = [
            z[k] for k in ("r", "tick", "age", "x", "live", "bomb", "cues", "line", "route", "wall", "smoke", "angle")
        ]
    i = np.arange(len(r))[:, None]
    peer = rotate(live)
    now = x[:, -1]
    team = np.arange(10) // 5
    side = np.broadcast_to(team, live.shape)
    allies = live[:, None, :] & (team[:, None] == team) & ~np.eye(10, dtype=bool)
    foes = live[:, None, :] & (team[:, None] != team)

    def pack(*stuff):
        return np.stack(stuff, axis=2).astype(float)

    def both(*stuff):
        return np.concatenate(stuff, axis=2)

    def sums(v):
        return (v * live).reshape(-1, 2, 5).sum(2)

    def peak(v):
        return (v * live).reshape(-1, 2, 5).max(2)

    def rel(v):
        return sums(v)[:, team] - sums(v)[:, 1 - team]

    hp = now[:, :, 5] / 100
    armor = now[:, :, 6] / 100
    price = now[:, :, 7] / 5000
    kit = now[:, :, 15] > 0
    active = now[:, :, 12] > 0
    inv = (now[:, :, 8] > 0) & (now[:, :, 9] == 0)
    early = np.broadcast_to(age[:, None], live.shape)
    near = np.exp(-route[:, -1] / 900)
    tight = np.exp(-line[:, -1] / 280)
    pts = now[:, :, :3]
    diff = pts[:, :, None] - pts[:, None]
    dist = np.linalg.norm(diff, axis=3)
    weight = np.exp(-dist / 700)
    enemy = (weight * foes).max(2)
    support = (weight * allies).max(2)
    meta = pack(
        side,
        early,
        side * early,
        hp,
        armor,
        price,
        kit,
        active,
        inv,
        rel(hp),
        rel(live.astype(float)),
        sums(live)[:, team],
    )
    vec = marker[:, None, :2] - pts[:, :, :2]
    facing = np.cos(np.deg2rad(now[:, :, 3]) - np.arctan2(vec[:, :, 1], vec[:, :, 0]))
    place = both(
        meta,
        pack(
            near,
            tight,
            line[:, -1] >= 200,
            facing,
            enemy,
            support,
            rel(near),
            (weight * foes).sum(2),
            (weight * allies).sum(2),
        ),
    )

    def motion(j, k):
        a = x[:, j, :, :3]
        b = x[:, k, :, :3]
        d = np.linalg.norm(a[:, :, None] - a[:, None], axis=3) - np.linalg.norm(b[:, :, None] - b[:, None], axis=3)
        speed = np.linalg.norm(a - b, axis=2).clip(max=140)
        toward = (line[:, j] - line[:, k]).clip(-130, 130)
        advance = (route[:, j] - route[:, k]).clip(-130, 130)
        gain = (d.clip(-220, 220) * foes * weight).sum(2)
        return pack(speed, toward, advance, gain, (x[:, j, :, 5] - x[:, k, :, 5]).clip(min=0))

    m = motion(2, 4)
    old = motion(1, 2)
    motion_base = both(place, m)

    def vision(opened):
        line_of_fire = foes * opened
        aim = np.exp(-angle / 18) * line_of_fire
        threats = aim.transpose(0, 2, 1)
        helper = allies.astype(float) @ aim
        shield = (helper * threats).max(2)
        cross = (line_of_fire * (allies.astype(float) @ line_of_fire)).sum(2)
        return pack(
            now[:, :, 14] > 0,
            line_of_fire.sum(2),
            aim.max(2),
            threats.max(2),
            (threats * inv[:, None, :]).max(2),
            shield,
            cross,
        )

    v = vision(wall & ~smoke)
    see = both(motion_base, v)

    def actions(a):
        own = a[:, :, :3]
        local = a[:, :, 3:5]
        total = a[:, :, 5:7]
        return np.log1p(own), np.log1p(total), np.log1p(local)

    own, total, local = actions(cue[:, -1])
    prev, prior, early_local = actions(cue[:, 1])
    heard = both(own, total, local)
    all_cues = both(see, heard)
    models = dict(
        place=place,
        motion=motion_base,
        stale=both(place, old),
        other_move=both(place, m[i, peer]),
        wall=both(motion_base, vision(wall)),
        sight=see,
        own=both(see, own),
        global_events=both(see, own, total),
        full=all_cues,
        other=both(see, own, total, local[i, peer]),
        prior=both(see, prev, prior, early_local),
    )
    strength = np.c_[
        age, (age - 15).clip(min=0), sums(live), sums(hp), sums(armor), sums(price), sums(kit)[:, 1], sums(active)[:, 1]
    ]
    strength_delta = np.c_[
        strength[:, :4], np.diff(strength[:, 4:10].reshape(len(r), 3, 2), axis=2).reshape(-1, 3), strength[:, -2:]
    ]
    # Direct pressure model sees team motion, engagement and ready weapons.
    proximity = np.c_[strength_delta, peak(near), sums(near), peak(tight), peak(enemy), sums(support)]
    movement = np.c_[proximity, sums(m[:, :, 0]), sums(m[:, :, 1]), sums(m[:, :, 3]), sums(inv)]
    direct = np.c_[
        movement,
        sums(v[:, :, 0]),
        peak(v[:, :, 2]),
        peak(v[:, :, 5]),
        sums(own[:, :, 0]),
        sums(own[:, :, 1]),
        sums(own[:, :, 2]),
    ]
    assert all(np.isfinite(z).all() for z in [direct, *models.values()])
    return r, tick, age, live, models, dict(strength=strength_delta, place=proximity, move=movement, direct=direct)


def labels(r, tick):
    with np.load(OUT / "fusepulse-labels-local.npz") as z:
        np.testing.assert_array_equal((r, tick), (z["r"], z["tick"]))
        return z["future"]


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    r, tick, age, live, models, _ = features()
    y = labels(r, tick)
    i, j = np.where(live)
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        idx = r[use]
        groups = list(sets(d, n, r, split))
        use_player = use[i]
        pred = {}
        for key, data in models.items():
            z = data[i, j]
            value = np.full_like(y, np.nan, dtype=float)
            for a, b in groups:
                value[i[b[i]], j[b[i]]] = multi(z[a[i]], y[live][a[i]], z[b[i]])
            assert np.isfinite(value[use][live[use]]).all()
            pred[key] = np.nan_to_num(value[use])
        np.savez_compressed(OUT / f"fusebehavior-{split}-local.npz", r=idx, tick=tick[use], **pred)
        diff = setup(d, r[i[use_player]])
        for h, task in enumerate(TASKS):
            truth = y[live][use_player, h]
            prob = {k: v[live[use]][:, h] for k, v in pred.items()}
            loss = {k: (v - truth) ** 2 for k, v in prob.items()}
            for k, v in prob.items():
                row = dict(
                    split=split,
                    task=task,
                    model=k,
                    n=len(v),
                    events=truth.sum(),
                    rate=truth.mean(),
                    forecast=v.mean(),
                    brier=loss[k].mean(),
                )
                for ref in ("place", "motion", "other_move", "wall", "sight", "own", "global_events", "other", "prior"):
                    row.update({ref + "_" + f: w for f, w in diff(loss[ref] - loss[k]).items()})
                rows.append(row)
        print("done", split, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "fusebehavior.csv", index=False)
    print(
        out.query("model=='full'")[
            [
                "split",
                "task",
                "rate",
                "brier",
                "place_gain",
                "motion_gain",
                "sight_gain",
                "sight_low",
                "sight_high",
                "other_gain",
                "other_low",
                "other_high",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
