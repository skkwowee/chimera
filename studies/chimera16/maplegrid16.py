"""Through-pause directed cues for every cross-team pair. Development only.

Each half-second endpoint uses the two players' current state. Earlier
sound and damage events are recorded per emitter and receiver. Anonymous
step proxies use distance at emission. Gun reports use a 2,000 unit
distance at bin end, neither accounts for masking. For the reaction
features keep the last cue fixed and measure heading, approach, brake
and fire in the following half second. The four snapshots end 1.5,
1, 0.5, and zero seconds before the pause. Zero all inactive pairs.

Separately label each player's next unique gun HP target and next unique
gun HP source within 192 ticks. No unique event includes exact ties.
Under 64 ticks and later are separate. These are spectator labels.
"""

import numpy as np
from competition16 import degrees
from gapfresh16 import rotate
from gapvoice16 import steps
from history16 import DEST, OUT, development
from islegrid16 import FILE as GRID
from islegrid16 import I, J
from oaknet16 import read
from shoalgrid16 import REV, unit

FILE = OUT / "maplegrid-local.npz"


def outcomes(r, valid):
    delay = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[r, :, :, 0][:, I, J]
    assert ((delay > 0) <= valid).all() and delay.max() <= 192

    def unique(raw):
        u = np.where(raw > 0, raw, 999).reshape(-1, 10, 5)
        t = u.min(2)
        hit = (t < 999) & ((u == t[:, :, None]).sum(2) == 1)
        return np.where(hit, u.argmin(2) + 5 * (t >= 64), 10)

    return np.stack([unique(delay), unique(delay[:, REV])], 2)


def main():
    z = read()
    r = z["r"]
    h = development()[1]
    x = h[r, -5:]
    live = z["live"]
    valid = live[:, I] & live[:, J]
    np.testing.assert_array_equal(live, x[:, -1, :, 5] > 0)
    with np.load(GRID) as f:
        np.testing.assert_array_equal(r, f["r"])
        np.testing.assert_array_equal(valid, f["valid"])
        edge = f["base"]
    with np.load(OUT / "pastview-local.npz") as f:
        vis = f["possible"][r, -4:][:, :, I, J]
        smoke = f["smoke"][r, -4:][:, :, I, J]
        blind = f["flash"][r, -4:] > 0
    with np.load(OUT / "fireclock-local.npz") as f:
        fire = f["counts"][r, -4:] > 0
    with np.load(OUT / "demosound-local.npz") as f:
        step = steps(h, r, f["events"][r, -4:, :, 1])[:, :, J, I] > 0
    pain = np.load(DEST / "contact_local.npy", mmap_mode="r")[r, -4:][:, :, J, I] > 0
    np.testing.assert_array_equal(vis[:, -1] & valid, edge[:, :, 9])
    pos = x[:, :, :, :3]
    speed = np.linalg.norm(np.diff(pos, axis=1), axis=3) / 125

    def support(v):
        team = v.reshape(len(v), 2, 5, 5)
        return (team.sum(2, keepdims=True) - team).reshape(v.shape)

    blocks = []
    last_gun = np.zeros_like(valid)
    for k in range(4):
        now = x[:, k + 1]
        dist = np.linalg.norm(pos[:, k + 1, J] - pos[:, k + 1, I], axis=2)
        aim = degrees(now)[:, I, J]
        focus = np.exp(-aim / 18)
        sight = vis[:, k] & valid
        ready = (now[:, :, 8] > 0) & (now[:, :, 9] == 0) & ~blind[:, k]
        gun = fire[:, k, J] & (dist <= 2000)
        rise = np.exp(-dist / 900)
        pressure = focus * sight * ready[:, I]
        # Information on other actors tracking the same target.
        friends = support(pressure)
        overlap = support(sight.astype(float))
        face = aim[:, REV]
        own = fire[:, k, I]
        step_k = step[:, k]
        taken = pain[:, k]
        general = [rise, focus, focus[:, REV], aim < 10, face < 10, ready[:, I], ready[:, J], speed[:, k, I]]
        evidence = [sight, sight[:, REV], step_k, gun, taken, smoke[:, k], blind[:, k, I], own]
        turn = focus - np.exp(-degrees(x[:, k])[:, I, J] / 18)
        old = pos[:, k]
        delta = pos[:, k + 1, I] - old[:, I]
        push = (unit(old[:, J] - old[:, I]) * delta).sum(2) / 125
        slow = speed[:, max(0, k - 1), I] - speed[:, k, I]
        cue = (vis[:, k - 1] | step[:, k - 1] | pain[:, k - 1] | last_gun) if k else np.zeros_like(sight)
        reaction = [push, turn, slow, cue * turn, cue * push, cue * slow, cue * own, cue * sight]
        crew = [
            friends,
            overlap,
            support((gun | step_k) & valid) / 4,
            support((own & sight).astype(float)),
            sight * (face < 30),
            pressure,
            pressure * friends,
            pressure[:, REV] * friends,
        ]
        block = np.stack(general + evidence + reaction + crew, 2).clip(-3, 3).astype(np.float16)
        block *= valid[:, :, None]
        assert np.isfinite(block).all()
        blocks.append(block)
        last_gun = gun
    grid = np.stack(blocks, 2)
    peer = rotate(live)
    label = outcomes(r, valid)
    swap = peer[:, I] * 5 + J % 5
    assert (valid == valid[np.arange(len(r))[:, None], swap] * valid).all()
    print(len(r), grid.shape, valid.sum(), (label < 10).sum((0, 1)), flush=True)
    np.savez(FILE, r=r, grid=grid, valid=valid, swap=swap, label=label)


if __name__ == "__main__":
    main()
