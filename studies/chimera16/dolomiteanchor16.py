"""Dolomite. Where could a surviving teammate cover the last casualty?

Use only the team suffering the anchor death at a no-screen pause.
Sample that teammate 8 ticks before death. Use five horizontal rays
at three distances from the friendly heading then. Test static access
from friendly positions now and after a quarter second of clipped
motion. These are hypothetical points, not locations of an opponent.
Zero these probes if the historical pose is missing. Shift control moves the fan by 90 degrees. Anonymous step and gun
agreement uses the sector relative to the observer at pause only.
Transfer of friendly telemetry is assumed. No future actor is an input.

Labels only. First subsequent opposing gun death involving the original
killer over the next 224 ticks. Ignore intervening fights. Name the
friendly participant and whether they trade or fall to a repeat.
Intervals 1..32, 33..96, 97..224 after decision. For the new killer
record survival, gun trade or another death over two more seconds.
Ties and no qualifying event remain null. Future rival identities
serve only to construct the labels and are never saved.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from dolomitebank16 import OUT
from dolomitebank16 import load as source
from history16 import development
from sight16 import TriangleMesh, clear, rtcore_scene
from zephyrview16 import eye

BANK = OUT / "dolomiteanchor-local.npz"


def identify(z):
    pieces = []
    for k in range(4):
        with np.load(OUT / f"dahliagrid-{k}-local.npz") as f:
            pieces.append((f["kills"], f["x"][:, 2]))
    kills = np.concatenate([v[0] for v in pieces])
    keys = pd.MultiIndex.from_arrays(kills[:, :2].T)
    take = ~keys.duplicated(keep=False)
    j = keys[take].get_indexer(pd.MultiIndex.from_arrays([z["r"], z["tick"] - 32]))
    assert j.min() >= 0
    ids = np.flatnonzero(take)[j]
    killer, fallen = kills[ids, 2:].T
    use = fallen // 5 == z["side"]
    assert (killer[use] // 5 != z["side"][use]).all()
    pose = np.zeros((len(j), 15), "f")
    pose[use] = np.concatenate([v[1] for v in pieces])[ids[use], fallen[use]]
    print("missing friendly pose", sum(use & (pose[:, 5] <= 0)), flush=True)
    return use, killer, pose


def replay(z, use, killer):
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    ev = ev[(ev[:, 5] == 1) & (ev[:, 3] >= 0)]
    lo, hi = np.searchsorted(ev[:, 0], [z["r"], z["r"] + 1])
    code = np.full(len(use), 90)
    delay, fall = np.full((2, len(use)), 999)
    for h in np.flatnonzero(use):
        _, tick, a, b, w, _, _ = ev[lo[h] : hi[h]].T
        dt = tick - z["tick"][h]
        gun = (w == 1) & (a >= 0) & (a // 5 != b // 5)
        actor = killer[h]
        assert ((dt == -32) & gun & (a == actor)).sum() == 1
        relevant = gun & ((a == actor) | (b == actor)) & (dt > 0) & (dt <= 224)
        if not relevant.any():
            continue
        lag = dt[relevant].min()
        hit = np.flatnonzero(relevant & (dt == lag))
        if len(hit) != 1:
            continue
        delay[h] = lag
        j = hit[0]
        lost = int(a[j] == actor)
        friendly = b[j] if lost else a[j]
        assert friendly // 5 == z["side"][h]
        end = np.flatnonzero((dt >= lag) & (dt <= lag + 128) & (b == a[j]))
        fate = 0
        if len(end):
            assert len(end) == 1
            fall[h] = dt[end[0]]
            fate = 1 if gun[end[0]] and fall[h] > lag else 2
        code[h] = ((friendly % 5 * 3 + np.searchsorted([32, 96], lag)) * 2 + lost) * 3 + fate
    print("paths", use.sum(), np.bincount(code[code < 90] % 6, minlength=6), flush=True)
    return dict(code=code, delay=delay, killer_fall=fall)


def probe(z, use, pose, d):
    g = z["g"]
    actor = np.flatnonzero(use[g])
    q = pose[g[actor]]
    current = z["past"][actor, -1]
    before = z["past"][actor, 2]
    anchor = eye(q)
    start = eye(current)
    delta = current[:, :3] - before[:, :3]
    delta[:, 2] = 0
    direction = np.deg2rad(current[:, 3, None])
    vec = anchor - start
    distance = np.linalg.norm(vec, axis=1)
    change = np.linalg.norm(anchor - eye(before), axis=1) - distance
    angle = np.arctan2(vec[:, 1], vec[:, 0])[:, None] - direction
    focus = np.cos(angle)
    pre = np.deg2rad(q[:, 3, None])
    shift = pre - direction
    aligned = np.c_[
        np.exp(-distance / 650),
        distance / 1000,
        change / 60,
        focus,
        np.sin(angle),
        np.cos(shift),
        np.sin(shift),
        q[:, 5] / 100,
        q[:, 7] / 5000,
        q[:, 14] > 0,
    ]
    maps = d["map"].to_numpy()[z["r"][g[actor]]]
    note = z["cue"][actor].any(2)
    result = {}
    for name, theta in [("front", 0), ("turn", 90)]:
        heading = pre + np.deg2rad(np.tile([-36, -12, 0, 12, 36], 3) + theta)
        radius = np.repeat([200, 550, 1100], 5)
        goal = (
            anchor[:, None, :]
            + np.stack([np.cos(heading), np.sin(heading), np.zeros_like(heading)], 2) * radius[None, :, None]
        )
        goal[:, :, 2] -= 12
        lines = np.zeros((len(q), 3, 15), bool)
        for arena in np.unique(maps):
            tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{arena}.tri", dtype="<f4").reshape(-1, 3, 3)
            scene = rtcore_scene.EmbreeScene()
            mesh = TriangleMesh(scene, tri)
            ix = np.flatnonzero(maps == arena)
            end = goal[ix].reshape(-1, 3)
            projected = start[ix] + delta[ix]
            allowed = clear(scene, start[ix], projected)
            projected[~allowed] = start[ix][~allowed]
            for k, base in enumerate((anchor[ix], start[ix], projected)):
                lines[ix, k] = clear(scene, base.repeat(15, axis=0), end).reshape(-1, 15)
            del mesh, scene, tri
        target = goal - start[:, None, :]
        offset = np.arctan2(target[:, :, 1], target[:, :, 0]) - direction
        bearing = (((np.rad2deg(offset) + 45) % 360) // 90).astype(int) % 4
        cue = np.take_along_axis(note, bearing[:, None, :], axis=2)
        aim = np.exp(-(1 - np.cos(offset)) * 12)
        point = lines[:, 0]
        now = point & lines[:, 1]
        gain = point & ~lines[:, 1] & lines[:, 2]
        interest = now | gain
        ready = (current[:, 14] <= 0) & (current[:, 8] > 0) & (current[:, 9] == 0)

        def bands(x):
            return x.reshape(-1, 3, 5).mean(2)

        extra = np.c_[bands(point), bands(now), bands(gain), bands(aim * interest), bands(aim * now * ready[:, None])]
        match = np.c_[bands(interest * cue[:, 0]), bands(interest * cue[:, 1]), bands(aim * interest * cue.any(1))]
        for k, value in [(name, extra), (name + "_match", match), ("anchor", aligned)]:
            result[k] = np.zeros((len(g), value.shape[1]), "f")
            result[k][actor] = value
        print(name, now.any(1).sum(), gain.any(1).sum(), flush=True)
    return result


def load():
    z = source()
    with np.load(BANK) as f:
        for k in ("r", "side", "tick"):
            np.testing.assert_array_equal(z[k], f[k])
        z.update(dict(f))
    return z


def main():
    z = source()
    use, killer, pose = identify(z)
    info = replay(z, use, killer)
    info.update(probe(z, use & (pose[:, 5] > 0), pose, development()[0]))
    info.update(use=use, **{k: z[k] for k in ("r", "tick", "side")})
    if BANK.exists():
        with np.load(BANK) as f:
            for k, v in info.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        np.savez(BANK, **info)


if __name__ == "__main__":
    main()
