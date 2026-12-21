"""Postplant casualties. Pool the player hazard across both teams.

Each plant with both sides alive counts once. Zero deaths after a short
round are retained. The factorized count model treats player deaths as
independent given the freeze-frame, an assumption tested on held series.
"""

import numpy as np
import pandas as pd
from gapdouble16 import setup
from gapfresh16 import rotate
from gaplanehold16 import transfer
from history16 import OUT, development, folds, load_forecasts
from recoverrace16 import binary


def inputs():
    with np.load(OUT / "fusefield-local.npz") as z:
        r, tick, x, clock, kit, live, route, wall, smoke, angle = [
            z[k] for k in ("r", "tick", "x", "clock", "kit", "live", "route", "wall", "smoke", "angle")
        ]
    i = np.arange(len(r))
    now = x[:, -1]
    side = np.arange(10) // 5
    peer = rotate(live)
    allies = live[:, None, :] & (side[:, None] == side) & ~np.eye(10, dtype=bool)
    foes = live[:, None, :] & (side[:, None] != side)

    def team(v):
        return (v * live).reshape(-1, 2, 5).sum(2)

    def lift(v):
        return v[:, side]

    def rel(v):
        return lift(v - v[:, ::-1])

    count = team(live)
    hp = now[:, :, 5] / 100
    armor = now[:, :, 6] / 100
    price = now[:, :, 7] / 5000
    status = np.c_[clock, count, team(hp), team(armor), team(price), kit.sum(1)]
    place = np.exp(-route[:, -1] / 900)
    near = place * live
    dist = np.linalg.norm(now[:, :, None, :3] - now[:, None, :, :3], axis=-1)
    reach = np.exp(-dist / 700)
    connect = (reach * allies).max(2)
    rival = (reach * foes).max(2)

    def layer(*args):
        return np.stack(args, axis=2)

    base = layer(
        np.broadcast_to(side, live.shape),
        hp,
        armor,
        price,
        kit,
        lift(count),
        rel(count),
        rel(team(hp)),
        rel(team(price)),
    )

    def join(*z):
        return np.concatenate(z, axis=2)

    position = join(
        base, layer(place, connect, rival, rel(team(place)), (reach * allies).sum(2), (reach * foes).sum(2))
    )

    def motion(j):
        diff = x[:, j, :, :3] - x[:, j - 1, :, :3]
        speed = np.linalg.norm(diff, axis=2).clip(max=125) / 125
        progress = ((route[:, j - 1] - route[:, j]) / 125).clip(-1, 1)
        old = x[:, j - 1, :, :3]
        delta = np.linalg.norm(old[:, :, None] - old[:, None], axis=3)
        point = x[:, j, :, :3]
        curr = np.linalg.norm(point[:, :, None] - point[:, None], axis=3)
        gain = (((delta - curr) / 220).clip(-1, 1) * reach * foes).sum(2)
        lost = (x[:, j - 1, :, 5] / 100 - hp).clip(0, 1)
        return layer(speed, progress, gain, lost)

    m = motion(2)

    def sight(block):
        pair = foes & block
        facing = np.exp(-angle / 18)
        view = pair * facing
        danger = view.transpose(0, 2, 1)
        available = (now[:, :, 8] > 0) & (now[:, :, 9] == 0)
        return layer(
            available,
            now[:, :, 14] > 0,
            pair.sum(2),
            pair.transpose(0, 2, 1).sum(2),
            view.max(2),
            danger.max(2),
            (danger * available[:, None, :]).max(2),
        )

    v = sight(wall & ~smoke)
    full = join(m, v)
    behavior = join(position, full)
    variants = dict(
        roster=base,
        place=position,
        motion=join(position, m),
        lag=join(position, motion(1)),
        raw=join(position, m, sight(wall)),
        full=behavior,
        other=join(position, full[i[:, None], peer]),
    )

    def maxside(v):
        return (v * live).reshape(-1, 2, 5).max(2)

    area = np.c_[status, team(near), maxside(near), maxside(rival), team(connect)]
    # Strong direct control includes exposure, cover and activity on each side.
    direct = np.c_[
        area,
        team(m[:, :, 1]),
        team(m[:, :, 0]),
        team(m[:, :, 3]),
        team(v[:, :, 0]),
        team(v[:, :, 1]),
        maxside(v[:, :, 2]),
        maxside(v[:, :, 4]),
    ]
    assert all(np.isfinite(z).all() for z in [direct, *variants.values()])
    return r, tick, live, variants, dict(roster=status, place=area, direct=direct)


def labels(r, tick):
    with np.load(OUT / "fuselabel-local.npz") as z:
        np.testing.assert_array_equal((r, tick), (z["r"], z["tick"]))
        first = z["first"]
    return first


def counts(p):
    mass = np.zeros((*p.shape[:1], 2, 6))
    mass[:, :, 0] = 1
    for j in range(5):
        q = p[:, [j, j + 5], None]
        mass = mass * (1 - q) + np.roll(mass, 1, axis=2) * q
    joint = (mass[:, 0, :, None] * mass[:, 1, None, :]).reshape(len(p), 36)
    np.testing.assert_allclose(joint.sum(1), 1)
    return joint


def sets(d, n, r, split):
    for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
        assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
        assert not name or name not in set(d["map"].iloc[tr])
        a, b = np.isin(r, tr), np.isin(r, te)
        if b.any():
            yield a, b


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    r, tick, live, models, _ = inputs()
    first = labels(r, tick)
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        idx = r[use]
        diff = setup(d, idx)
        saved = {}
        for sec in (2, 5, 10):
            y = (first > 0) & (first <= 64 * sec)
            assert not y[~live].any()
            pred = {k: np.zeros(live.shape) for k in models}
            seen = np.zeros(len(r), int)
            for a, b in sets(d, n, r, split):
                seen[b] += 1
                for k, z in models.items():
                    pred[k][b] = np.where(
                        live[b],
                        binary(
                            z.reshape(-1, z.shape[2]), y.ravel(), (live & a[:, None]).ravel(), np.repeat(b, 10)
                        ).reshape(-1, 10),
                        0,
                    )
            np.testing.assert_array_equal(seen, use)
            p = {k: v[use] for k, v in pred.items()}
            saved.update({f"{k}_{sec}": v for k, v in p.items()})
            truth = y[use]
            cls = 6 * truth[:, :5].sum(1) + truth[:, 5:].sum(1)
            for task in ("players", "counts", "any"):
                target = dict(players=truth, counts=np.eye(36)[cls], any=(cls > 0)[:, None])[task]
                out = {
                    k: (v if task == "players" else counts(v) if task == "counts" else 1 - counts(v)[:, :1])
                    for k, v in p.items()
                }
                loss = {k: ((v - target) ** 2).sum(1) for k, v in out.items()}
                for k in out:
                    row = dict(
                        split=split,
                        seconds=sec,
                        task=task,
                        model=k,
                        n=len(idx),
                        players=live[use].sum(),
                        deaths=truth.sum(),
                        expected=p[k].sum(),
                        brier=loss[k].mean(),
                    )
                    for ref in ("roster", "place", "motion", "lag", "raw", "other"):
                        row.update({ref + "_" + key: val for key, val in diff(loss[ref] - loss[k]).items()})
                    rows.append(row)
        np.savez_compressed(OUT / f"fuserisk-{split}-local.npz", r=idx, tick=tick[use], **saved)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "fuserisk.csv", index=False)
    print(
        out.query("model=='full' and task=='players'")[
            [
                "split",
                "seconds",
                "n",
                "players",
                "deaths",
                "expected",
                "brier",
                "place_gain",
                "motion_gain",
                "motion_low",
                "motion_high",
                "other_gain",
                "other_low",
                "other_high",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
