"""Cutoff-only directed opponent features on every preplant clock.

One candidate per living shooter and opposing target. For static,
velocity, lateral and axial tests compare physically clear sampled
lines. Moving the shooter can expose a target and moving the target
can expose them to a stationary shooter. A line is an opportunity,
not evidence of perception, an actual peek or a feasible player path.

Save firearm damage labels separately, with ties split over first edges.
"""

import numpy as np
import pandas as pd
from commitwave16 import data
from competition16 import degrees
from firstrike16 import I, J
from gapvoice16 import steps
from history16 import DEST, OUT, development, load_forecasts
from startcover16 import project


def features(d, h, g):
    r = g["r"]
    n = len(r)
    x = h[r, -1]
    live = g["live"]
    np.testing.assert_array_equal(live, x[:, :, 5] > 0)
    valid = live[:, I] & live[:, J]

    def pair(v):
        return v[:, I, J]

    def bank(*cols):
        q = np.stack(np.broadcast_arrays(*cols), axis=2).astype("f")
        assert q.shape[:2] == valid.shape and np.isfinite(q).all()
        return q * valid[:, :, None]

    near = pair(np.exp(-np.linalg.norm(x[:, None, :, :3] - x[:, :, None, :3], axis=3) / 900))
    aim = degrees(x)
    theta = pair(aim)
    a, b = np.exp(-theta / 20), np.exp(-aim[:, J, I] / 20)
    old = np.exp(-degrees(h[r, -2]) / 20)
    prior = pair(old)
    before = old[:, J, I]
    with np.load(OUT / "pastview-local.npz") as z:
        seen = z["possible"][r, -1]
        recent = z["possible"][r, -4:-1].any(1)
        smoke = z["smoke"][r, -1]
        blind = z["flash"][r, -1] > 0
    wall = np.load(OUT / "sight-local.npy", mmap_mode="r")[r, -1].any(3)
    view = pair(seen)
    rev = seen[:, J, I]
    equip = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1]
    ready = (equip[..., 0] >= 4) & (equip[..., 1] > 0) & (equip[..., 2] == 0) & ~blind
    weapon = ready[:, I]
    shots = np.load(OUT / "fireclock-local.npz")["counts"][r]
    fire = shots.any(1)
    enemies = np.load(OUT / "demosound-local.npz")["events"][r, -4:, :, 1]
    foot = steps(h, r, enemies) > 0
    hear = foot.any(1)
    health = x[:, :, 5] / 100
    gear = (x[:, :, 7] / 5000).clip(max=1.4)
    speed = g["stride"][:, -1]
    hit = np.load(DEST / "contact_local.npy", mmap_mode="r")[r, -4:].any(1)
    own = bank(
        near,
        near * near,
        a,
        b,
        a * b,
        near * a,
        near * b,
        prior,
        before,
        view,
        rev,
        view * a,
        rev * b,
        pair(wall),
        wall[:, J, I],
        pair(smoke),
        weapon,
        ready[:, J],
        health[:, I],
        health[:, J],
        gear[:, I],
        gear[:, J],
        speed[:, I],
        speed[:, J],
        blind[:, I],
        blind[:, J],
        I < 5,
    )
    cue = bank(
        fire[:, I],
        fire[:, J],
        shots[:, -1, I] > 0,
        shots[:, -1, J] > 0,
        pair(recent),
        recent[:, J, I],
        pair(hit),
        hit[:, J, I],
        pair(hear),
        hear[:, J, I],
        hear[:, J, I] * (a - prior),
        fire[:, J] * (a - prior),
    )
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")[r]

    def movement(k):
        both = grid[:, :, k, :, 1, 1].any(2)
        anymove = grid[:, :, k].any((2, 3, 4))
        return bank(
            both,
            anymove,
            near * both,
            a * both,
            b * both,
            grid[:, :, k, :, 1, 0].any(2),
            grid[:, :, k, :, 0, 1].any(2),
            anymove * a,
        )

    lines, room = project(d, h)
    # Both current assignments and permuted opponent identities are valid.
    # Reassign lines only, preserving every actor's marginal opportunity.
    p = g["peer"]
    row = r[:, None]

    def change(offset, wrong=False):
        j = p[:, J] if wrong else J
        i = p[:, I] if wrong else I
        out = lines[row, I, j, offset : offset + 4]
        back = lines[row, J, i, offset : offset + 4]
        free = out.any(2)
        opened = back.any(2)
        either = free | opened
        return bank(
            free,
            opened,
            out[:, :, 1:3].any(2),
            back[:, :, 1:3].any(2),
            either * a,
            either * b,
            either * near,
            either * a * b,
            a * free * weapon,
            b * opened * ready[:, J],
        )

    main = change(0)
    swapped = change(0, True)
    np.testing.assert_array_equal(main[:, :, 0].reshape(n, 10, 5).sum(2), swapped[:, :, 0].reshape(n, 10, 5).sum(2))
    support = bank(room[row, I, :4].mean(2), room[row, J, :4].mean(2))
    return dict(
        r=r,
        valid=valid,
        state=own,
        cue=cue,
        forward=movement(0),
        reverse=movement(1),
        room=support,
        side=main,
        axial=change(4),
        lag=change(8),
        wrong=swapped,
    )


def outcomes(r, valid):
    gun = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[r, :, :, 0][:, I, J]
    time = np.where(gun > 0, gun, 193)
    assert not ((time < 193) & ~valid).any()
    first = time.min(1)
    top = (time == first[:, None]) & (first[:, None] < 193)
    y = top / top.sum(1, keepdims=True).clip(min=1)
    return dict(y=y, first=first, top=top, time=time)


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    g, _ = data()
    z = features(d, h, g)
    r = z["r"]
    np.savez(OUT / "edgeboard-local.npz", **z)
    t = outcomes(r, z["valid"])
    np.savez(OUT / "edgeboard-labels-local.npz", r=r, **t)
    y = t["y"]
    out = []
    for name, m in [("all", r >= 0), ("core", r < n), ("extra", r >= n)]:
        for key in ["valid", "view", "clear", "velocity", "lateral", "hidden", "lateral_only"]:
            static = z["state"][:, :, 13] > 0
            move = z["forward"][:, :, 0] > 0
            lateral = z["side"][:, :, :2].any(2)
            mask = (
                dict(
                    valid=z["valid"],
                    view=z["state"][:, :, 9] > 0,
                    clear=static,
                    velocity=move,
                    lateral=lateral,
                    hidden=~static,
                    lateral_only=lateral & ~static & ~move,
                )[key]
                & z["valid"]
            )
            mass = (mask * y).sum(1)
            out.append(
                dict(
                    pool=name,
                    scope=key,
                    n=m.sum(),
                    edges=mask[m].sum(),
                    possible=mask[m].any(1).sum(),
                    events=(t["first"][m] <= 192).sum(),
                    tied=(t["top"][m].sum(1) > 1).sum(),
                    first_mass=mass[m].sum(),
                    early=mass[m & (t["first"] <= 64)].sum(),
                    late=mass[m & (t["first"] > 64)].sum(),
                )
            )
    df = pd.DataFrame(out)
    df.to_csv(OUT / "edgeboard.csv", index=False)
    print(df.head(7).to_string(index=False))


if __name__ == "__main__":
    main()
