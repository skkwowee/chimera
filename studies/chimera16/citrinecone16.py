"""Citrine. Could two listeners' anonymous reports describe one event?

Only friendly poses and reported sectors, static map walls, ammo and
flash. An active sector supplies a fan of hypothetical ground-plane
points over five distances and seven angles at the bin midpoint.
Score which are consistent with reports from another teammate in the
same channel and bin and with that teammate's nominal radius. Test
static wall access from the listener at the pause and after another
quarter-second of straight travel. These samples are fixed probes,
not estimated enemy tracks. No points are retained or shown.

Controls change only agreement evidence. Shift rotates other players'
time bins. Turn rotates only their sector by a quadrant. Swap assigns
another player's support statistics to this player in the same group.
Motion, map and original personal cues stay fixed for each. All
history ends at the pause. No enemy positions or future data read.
"""

from pathlib import Path

import numpy as np
from citrinebank16 import OUT, load
from citrinenet16 import dense
from history16 import development
from sight16 import TriangleMesh, clear, rtcore_scene
from zephyrview16 import eye

BANK = OUT / "citrinecone-local.npz"


def build(d, z):
    notes = z["cue"]
    hist = z["past"]
    g = z["g"]
    pos = hist[:, 4]
    theta = np.deg2rad(pos[:, 3])
    delta = pos[:, :3] - hist[:, 2, :3]
    delta[:, 2] = 0
    now = eye(pos)
    sides = d["map"].to_numpy()[z["r"]][g]
    row, channel, age, sector = np.where(notes)
    team, slot = g[row], z["slot"][row] % 5
    print("reports", len(row), flush=True)
    # Match the pause-relative heading convention in Sapphire.
    anchor = (hist[:, 1:5, :3] + hist[:, :4, :3])[:, ::-1] / 2
    origin = anchor[row, age]
    radii = np.where(channel == 0, 1100, 2000)
    angles = np.deg2rad(np.tile(np.arange(-36, 37, 12), 5))
    radius = np.repeat([0.12, 0.25, 0.42, 0.65, 0.9], 7)
    bearing = theta[row, None] + sector[:, None] * (np.pi / 2) + angles
    point = (
        origin[:, None, :]
        + np.stack([np.cos(bearing), np.sin(bearing), np.zeros_like(bearing)], -1)
        * (radii[:, None] * radius)[..., None]
    )
    point[:, :, 2] += 48
    rays = np.zeros((2, *point.shape[:2]), bool)
    for name in np.unique(sides):
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        ix = np.flatnonzero(sides[row] == name)
        for a in range(0, len(ix), 4096):
            j = ix[a : a + 4096]
            start = now[row[j]]
            move = start + delta[row[j]]
            good = clear(scene, start, move)
            for k, p in enumerate((start, move)):
                direct = clear(scene, p.repeat(len(radius), axis=0), point[j].reshape(-1, 3)).reshape(len(j), -1)
                rays[k, j] = direct if k == 0 else np.where(good[:, None], direct, rays[0, j])
        del mesh, scene, tri
    focus = np.exp(-np.abs((bearing - theta[row, None] + np.pi) % (2 * np.pi) - np.pi) / 0.55)
    weight = np.stack(
        [
            np.ones_like(focus),
            focus,
            rays[0],
            rays[1] & ~rays[0],
            rays[0] * focus,
            focus * (rays[1] & ~rays[0]),
            1 - radius[None, :] + 0 * focus,
        ],
        2,
    )

    def features(flags):
        q = (weight * flags[:, :, None]).mean(1).astype("f")
        out = np.zeros((len(hist), 2, 2, q.shape[1]), "f")
        np.maximum.at(out, (row, channel, (age >= 2).astype(int)), q)
        return out.reshape(len(hist), -1)

    bank = dict(solo=features(np.ones_like(focus)))
    lookup = dense(z, np.arange(len(g)) + 1) - 1
    combine = np.zeros((3, len(row), len(radius)), bool)
    for ally in range(5):
        h = lookup[team, ally]
        use = np.flatnonzero((h >= 0) & (slot != ally))
        for a in range(0, len(use), 4096):
            sub = use[a : a + 4096]
            mate = h[sub]
            vec = point[sub] - anchor[mate, age[sub], None]
            vec[:, :, 2] -= 48
            close = np.linalg.norm(vec, axis=2) <= radii[sub, None]
            off = np.arctan2(vec[:, :, 1], vec[:, :, 0]) - theta[mate, None]
            quad = (((np.rad2deg(off) + 45) % 360) // 90).astype(int) % 4
            for test, (lag, rot) in enumerate([(0, 0), (2, 0), (0, 1)]):
                mask = notes[mate, channel[sub], (age[sub] + lag) % 4]
                same = np.take_along_axis(mask, (quad + rot) % 4, axis=1)
                combine[test, sub] |= close & same
    for k, data in zip(("match", "shift", "turn"), combine, strict=True):
        bank[k] = features(data)
        print(k, data.any(1).sum(), flush=True)
    bank["swap"] = bank["match"][z["peer"]]
    return bank


def main():
    z = load()
    result = build(development()[0], z)
    for k in ("r", "tick", "side", "slot", "g"):
        result[k] = z[k]
    if BANK.exists():
        with np.load(BANK) as f:
            for k, v in result.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        np.savez(BANK, **result)


if __name__ == "__main__":
    main()
