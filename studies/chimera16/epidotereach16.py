"""Epidote. Cover lanes that become available on a short strafe.

Use a lost teammate's final pre-kill sample and positions of living
teammates. Cast a horizontal fan from that friendly pose. For every
survivor test access now, 1/4 second earlier, continuing recent motion,
reversing it, and hypothetical lateral steps either way by 32 or 96 units.
Both eye and waist segments must be clear for a translation. This is a
static opportunity proxy, not navigation, actual vision, or a speed model.
Track whether apparent aim is converging on the lane and whether a
second living teammate has an overlapping line. Inputs include no enemy
locations, future motion or exposure. The separate Beryl history uses
smoke, flash and scope estimates. These extra rays ignore smoke. Freeze
or reverse the motion probes for controls. Preserve missing poses as zero.
"""

from pathlib import Path

import numpy as np
from dolomiteanchor16 import identify
from epidotebank16 import OUT
from epidotebank16 import load as source
from history16 import development
from sight16 import TriangleMesh, clear, rtcore_scene
from zephyrview16 import eye

BANK = OUT / "epidotereach-local.npz"


def load(second=True):
    assert second
    z = source(True)
    with np.load(BANK) as f:
        for k in ("r", "tick", "side"):
            np.testing.assert_array_equal(f[k], z[k])
        z.update(dict(f))
    return z


def unit(angle):
    return np.stack([np.cos(angle), np.sin(angle), np.zeros_like(angle)], -1)


def probe(z, pose, a):
    g = z["g"][a]
    q = pose[g]
    p = z["past"][a]
    now = p[:, -1]
    start = eye(now)
    old = eye(p[:, 2])
    anchor = eye(q)
    heading = np.deg2rad(now[:, 3])
    move = start - old
    move[:, 2] = 0
    move *= np.minimum(1, 68 / np.linalg.norm(move, axis=1, keepdims=True).clip(1))
    lateral = unit(heading + np.pi / 2)
    stops = np.stack(
        [
            start,
            old,
            start + move,
            start - move,
            start + 2 * move,
            start - 2 * move,
            start + 32 * lateral,
            start - 32 * lateral,
            start + 96 * lateral,
            start - 96 * lateral,
        ],
        1,
    )
    radius = np.repeat([180, 400, 760, 1280], 5)
    yaw = np.deg2rad(q[:, 3, None] + np.tile([-40, -14, 0, 14, 40], 4))
    goal = anchor[:, None, :] + unit(yaw) * radius[None, :, None]
    goal[:, :, 2] -= 12
    hits = np.zeros((len(g), 10, 20), bool)
    maps = development()[0]["map"].to_numpy()[z["r"][g]]
    for arena in np.unique(maps):
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{arena}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        i = np.flatnonzero(maps == arena)
        s = start[i]
        goals = goal[i].reshape(-1, 3)
        valid = clear(scene, anchor[i].repeat(20, axis=0), goals).reshape(-1, 20)
        for k in range(10):
            b = stops[i, k]
            lines = clear(scene, b.repeat(20, axis=0), goals).reshape(-1, 20)
            if k >= 2:
                h = np.array([0, 0, 29])
                good = clear(scene, s, b) & clear(scene, s - h, b - h)
                # A stationary projection stays at its current location.
                blocked = ~good
                lines[blocked] = hits[i[blocked], 0]
            hits[i, k] = valid & lines
        del mesh, scene, tri

    def focus(pos, direction):
        aim = goal - pos[:, None]
        gap = np.arctan2(aim[:, :, 1], aim[:, :, 0]) - direction[:, None]
        return np.exp(-12 * (1 - np.cos(gap)))

    aim = focus(start, heading)
    before = focus(old, np.deg2rad(p[:, 2, 3]))
    present = hits[:, 0]
    left = hits[:, 6] | hits[:, 8]
    right = hits[:, 7] | hits[:, 9]
    opened = (left | right) & ~present
    short = (hits[:, 6] | hits[:, 7]) & ~present
    unmasked = (now[:, 14] <= 0) & (now[:, 8] > 0) & (now[:, 9] == 0)
    aligned = aim * unmasked[:, None]
    original = aligned * present

    def peers(v):
        together = np.zeros((len(z["r"]), 20))
        np.add.at(together, g, v.astype(float))
        return (together[g] - v).clip(0, 1)

    partner = peers(original)

    def reduce(*values):
        return np.stack([v.mean(1) for v in values], 1)

    base = reduce(
        present,
        original,
        present & ~hits[:, 1],
        hits[:, 1] & ~present,
        original - before * hits[:, 1],
        opened,
        short,
        opened * aligned,
        short * aligned,
        opened * (aim - before),
        opened * (left & right),
    )
    shared = reduce(
        present * partner,
        original * partner,
        opened * partner,
        opened * peers(opened * aligned),
        present * peers(opened * aligned),
    )

    def trajectory(near, far):
        x = hits[:, near]
        y = hits[:, far]
        new = (x | y) & ~present
        return reduce(
            x,
            y,
            x & ~present,
            new,
            present & ~x,
            present & ~(x | y),
            new * aligned,
            x * aligned,
            new * (aim - before),
            new * partner,
            x * peers(x * aligned),
            new * peers(new * aligned),
        )

    out = {}
    for k, v in dict(strafe=base, shared=shared, advancing=trajectory(2, 4), retreating=trajectory(3, 5)).items():
        out[k] = np.zeros((len(z["g"]), v.shape[1]), "f")
        out[k][a] = v
        assert np.isfinite(v).all()
    print(
        "actors now lateral forward",
        len(g),
        present.any(1).sum(),
        opened.any(1).sum(),
        ((hits[:, 2] | hits[:, 4]) & ~present).any(1).sum(),
        flush=True,
    )
    return out


def main():
    z = source(True)
    use, _, pose = identify(z)
    np.testing.assert_array_equal(use, z["use"])
    a = np.flatnonzero((use & (pose[:, 5] > 0))[z["g"]])
    result = probe(z, pose, a)
    result.update({k: z[k] for k in ("r", "tick", "side")})
    if BANK.exists():
        with np.load(BANK) as f:
            assert set(f) == set(result)
            for k, v in result.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        np.savez(BANK, **result)


if __name__ == "__main__":
    main()
