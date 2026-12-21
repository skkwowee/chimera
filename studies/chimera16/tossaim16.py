"""Predict the next C4 holder's XY conditional on a logged pickup.

The object is not tracked. A living carrier drop is not necessarily
intentional. The target reflects player movement and grabbing range in
addition to item physics. Estimate XY offsets in world units from the
last holder at tick -1. Apply both training regimes to the exact same
held events, including across mechanisms. No timing or identity of a
later recovery is a predictor. These labels only stratify evaluation.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from gapdouble16 import setup
from gaplanehold16 import transfer
from history16 import OUT, development, folds, load_forecasts
from recoveraim16 import project
from sight16 import TriangleMesh, rtcore_scene


def inputs(d):
    banks = []
    for name in ("recover", "toss"):
        with np.load(OUT / f"{name}grid-local.npz") as z:
            np.testing.assert_array_equal(z["lags"], [64, 32, 1, 0])
            np.testing.assert_array_equal(z["wait"] > 0, z["confirmed"])
            banks.append({k: z[k] for k in ("x", "r", "clock", "wait", "picker", "who", "pickup_xyz", "present")})
    data = {k: np.concatenate([v[k] for v in banks]) for k in banks[0]}
    r, x, who = data["r"], data["x"], data["who"]
    row = np.arange(len(r))
    alive = x[row, -1, who, 5] > 0
    np.testing.assert_array_equal(alive, row >= len(banks[0]["r"]))
    p = x[row, -2, who]
    assert (p[:, 5] > 0).all() and data["present"][row, :, who].all()
    delta = data["pickup_xyz"][:, :2] - p[:, :2]
    peers = (x[:, -1, :5, 5] > 0) & (np.arange(5) != who[:, None])
    distance = np.linalg.norm(x[:, -1, :5, :3] - p[:, None, :3], axis=2)
    nearest = np.where(peers, distance, np.inf).argmin(1)
    available = peers.any(1)
    assert (nearest[available] != who[available]).all()

    def unit(yaw):
        angle = np.deg2rad(yaw)
        return np.c_[np.cos(angle), np.sin(angle)]

    def speed(a):
        return a / np.linalg.norm(a, axis=1, keepdims=True).clip(min=1)

    aim = unit(p[:, 3])
    old = unit(x[row, 0, who, 3])
    other = unit(x[row, -1, nearest, 3]) * available[:, None]
    velocity = speed((p[:, :2] - x[row, 1, who, :2]) / 100)
    early = speed((x[row, 1, who, :2] - x[row, 0, who, :2]) / 100)
    gap = np.zeros((len(r), 3))
    # Project horizontal room at the same origin for all headings.
    for name, ix in d.iloc[r].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        origin = p[ix, :3].copy()
        origin[:, 2] += 42 - 12 * p[ix, 11]
        for j, v in enumerate([aim, old, other]):
            ray = v[ix].copy()
            # A missing alternate player gets zero direction after the cast.
            ray[~ray.any(1)] = [1, 0]
            direction = np.c_[ray, np.zeros(len(ix), dtype="f")]
            gap[ix, j] = scene.run(origin, direction, query="DISTANCE").clip(0, 200)
        del mesh, scene, tri
    assert np.isfinite(gap).all()

    def block(*a):
        return np.stack(a, axis=2)

    def wall(v, index):
        return block(v, velocity, v * gap[:, index, None] / 200, v * np.sin(np.deg2rad(p[:, 4:5])), v * p[:, 11:12])

    forms = dict(
        origin=block(aim * 0),
        old=block(old),
        peer=block(other),
        velocity=block(velocity),
        facing=block(aim),
        motion=block(aim, velocity),
        wall=wall(aim, 0),
        old_wall=wall(old, 1),
        peer_wall=wall(other, 2),
        prior_motion=block(aim, early),
    )
    # A short pass may be intercepted before reaching its unconstrained
    # landing point. Use the nearest living teammate without identifying
    # the person who eventually picks up the bomb.
    offset = x[row, -1, nearest, :2] - p[:, :2]
    close = np.exp(-distance[row, nearest, None] / 250) * available[:, None]
    toward = speed(offset / 25)
    aligned = (toward * aim).sum(1, keepdims=True).clip(0, 1) ** 4
    forms["ally"] = np.concatenate(
        [forms["wall"], block(aim * close, aim * close * aligned, toward * close, velocity * close)], axis=2
    )
    # Distinct from nearest-ally distance: pool proximity to a ray among
    # all four candidate teammates. Extrapolate a quarter second with
    # frozen velocity. No wall collision, friction or inventory updates.
    loc = x[:, -1, :5, :3]
    shift = (loc - x[:, 1, :5, :3]) * 0.5
    shift *= np.minimum(1, 65 / np.linalg.norm(shift, axis=2, keepdims=True).clip(min=1))
    order = np.tile(np.arange(5), (len(x), 1))
    for step in range(4, 0, -1):
        candidate = (np.arange(5) + step) % 5
        order = np.where(peers & peers[:, candidate], candidate, order)
    np.testing.assert_array_equal(np.sort(order, axis=1), np.broadcast_to(np.arange(5), order.shape))

    def intercept(change, direction=aim):
        diff = loc + change - p[:, None, :3]
        forward = (diff[:, :, :2] * direction[:, None, :]).sum(2)
        side = diff[:, :, :2] - direction[:, None, :] * forward[:, :, None]
        miss = np.linalg.norm(np.dstack([side, diff[:, :, 2]]), axis=2)
        separation = np.clip(forward, 0, 350)
        weight = peers * (forward > 0) * np.exp(-((miss / 75) ** 2) - separation / 200)
        best = weight.argmax(1)
        w = weight[row, best, None]
        tight = w * np.exp(-separation[row, best, None] / 110)
        across = side[row, best] / 75
        return np.concatenate([forms["ally"], block(w * aim, tight * aim, w * across, w * velocity)], axis=2)

    forms.update(
        ray=intercept(0),
        backward=intercept(0, -aim),
        ahead=intercept(shift),
        reverse=intercept(-shift),
        wrong=intercept(shift[row[:, None], order]),
    )
    return data, delta, alive, available, forms


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    data, delta, alive, available, forms = inputs(d)
    r, wait = data["r"], data["wait"]
    pickup = wait > 0
    same = data["who"] == data["picker"]
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        pred = {(source, name): np.full_like(delta, np.nan) for source in ("death", "toss") for name in forms}
        for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            train, test = np.isin(r, tr) & pickup, np.isin(r, te)
            if not test.any():
                continue
            assert np.isnan(pred["death", "wall"][test]).all()
            for (source, key), arr in pred.items():
                arr[test] = project(forms[key], delta, train & (alive == (source == "toss")), test)
        assert all(np.array_equal(np.isfinite(v).all(1), use) for v in pred.values())
        with np.load(OUT / f"recoveraim-{split}-local.npz") as prior:
            check = use & ~alive
            np.testing.assert_array_equal(prior["r"], r[check])
            for key in ("wall", "motion", "facing", "velocity", "old", "peer"):
                np.testing.assert_allclose(pred["death", key][check], prior[key], atol=0.001)
        for category, select in [("death", ~alive), ("toss", alive)]:
            own = select & use & pickup
            groups = dict(
                all=own,
                fast=own & (wait <= 32),
                mid=own & (wait > 32) & (wait <= 128),
                later=own & (wait > 128),
                quick=own & (wait <= 128),
                peer_available=own & available,
            )
            if category == "toss":
                groups.update(
                    self_pick=own & same,
                    teammate=own & ~same,
                    team_fast=own & ~same & (wait <= 32),
                    team_later=own & ~same & (wait > 128),
                    self_quick=own & same & (wait <= 128),
                    self_later=own & same & (wait > 128),
                    after_freeze=own & (data["clock"] >= 1),
                )
            for scope, at in groups.items():
                if at.sum() < 10:
                    continue
                diff = setup(d, r[at])
                losses = {k: np.linalg.norm(v[at] - delta[at], axis=1).astype(float) for k, v in pred.items()}
                for (source, key), v in losses.items():
                    if source != category and key not in ("facing", "motion", "wall", "ally", "ahead", "ray"):
                        continue
                    row = dict(
                        split=split,
                        cohort=category,
                        scope=scope,
                        training=source,
                        model=key,
                        n=len(v),
                        series=d.series.iloc[r[at]].nunique(),
                        error=v.mean(),
                        median=np.median(v),
                        within100=(v <= 100).mean(),
                        above250=(v > 250).mean(),
                        shift=np.linalg.norm(pred[source, key][at], axis=1).mean(),
                    )
                    control = {
                        "origin": (source, "origin"),
                        "facing": (source, "facing"),
                        "motion": (source, "motion"),
                        "wall": (source, "wall"),
                        "lag": (source, "old_wall"),
                        "ally": (source, "ally"),
                        "static": (source, "ray"),
                        "backward": (source, "backward"),
                        "reverse": (source, "reverse"),
                        "rotated": (source, "wrong"),
                        "peer": (source, "peer_wall"),
                        "cross": ("death" if source == "toss" else "toss", key),
                    }
                    for tag, ref in control.items():
                        if tag in ("ally", "static", "reverse", "rotated", "backward") and key not in ("ahead", "ray"):
                            continue
                        if key not in ("wall", "ally", "motion", "facing", "ahead", "ray") and tag != "origin":
                            continue
                        row.update({tag + "_" + k: x for k, x in diff(losses[ref] - v).items()})
                    rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "tossaim.csv", index=False)
    print(
        table.query(
            "cohort==training and model=='ray' and cohort=='toss' and scope in ['all','fast','later','teammate']"
        )
        .loc[
            :,
            [
                "split",
                "cohort",
                "scope",
                "model",
                "n",
                "error",
                "ally_gain",
                "backward_gain",
                "reverse_gain",
                "rotated_gain",
            ],
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
