"""Yarrowbay. Fine sight samples and attributable HP changes.

Every four ticks from 4 through 128 after the Salal injury, sample
both screens for each living opposing pair that lacked sight both ways
at impact. Use the same estimated wall, smoke, flash and scope rules as
Xylia, auditing exact agreement at the previous quarter-second grid.
For the first new opponent of each player, find who first deals positive
gun damage to the other in the interval from the sample through 31 ticks
later. Simultaneous first hits count with outgoing for both perspectives.
No exchange or no new opponent are distinct outcomes. Compare to the
previous personal discharge convention. All future observations are
training labels and offline diagnostics only.
"""

from pathlib import Path

import numpy as np
from competition16 import degrees
from history16 import OUT, development
from perception16 import frame
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from willowfinbank16 import BANK, REV, K, V
from xylialabel16 import LABEL as OLD
from xyliareact16 import cue
from yarrowbaygrid16 import FILE, GRID, OFF

LABEL = OUT / "yarrowbaylabel-local.npz"


def sight(t):
    with np.load(GRID) as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        x = f["x"][:, 1:]
    n = len(t["r"])
    count = len(OFF) - 1
    ix = np.repeat(np.arange(n), count)
    d = development()[0].iloc[t["r"][ix]].reset_index(drop=True)
    d["seconds"] = np.rint(t["context"][ix, 1].astype(float) * 90 * 64) / 64 + np.tile(OFF[1:], n) / 64
    sm = clouds(d)
    x = x.reshape(-1, 10, 15)
    screen = np.zeros((len(ix), 50), "f")
    ok = cue(t)
    for name, rows in d.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for a in range(0, len(rows), 4000):
            k = rows[a : a + 4000]
            b = ix[k]
            p = x[k[:, None], t["order"][b]]
            fov = frame(p, p[..., 10] > 0)[1]
            r, edge = np.where(fov[:, V, K] & (p[:, V, 14] <= 0) & ok[b])
            i, j = V[edge], K[edge]
            eye = p[r, i, :3].copy()
            eye[:, 2] += 64 - 18 * p[r, i, 11]
            head = p[r, j, :3].copy()
            head[:, 2] += 64 - 18 * p[r, j, 11]
            body = p[r, j, :3].copy()
            body[:, 2] += 45 - 14 * p[r, j, 11]
            keep = clear(scene, eye, body) | clear(scene, eye, head)
            ids = np.flatnonzero(keep)
            keep[ids] &= ~obscured(sm, k[r[ids]], eye[ids], body[ids])
            aim = degrees(p)[r, i, j]
            screen[k[r], edge] = np.exp(-aim / 15) * keep
        print(name, len(rows), flush=True)
        del mesh, scene, tri
    return screen.reshape(n, count, 50)


def contact(screen, t, step):
    n = len(screen)
    row = np.arange(n)[:, None]
    when = OFF[step::step]
    s = screen[:, step - 1 :: step]
    other = s[:, :, REV]
    available = (s > 0) | (other > 0)
    rank = available * (1 + np.maximum(s, other) + 2 * np.arange(len(when), 0, -1)[None, :, None])
    a = rank.reshape(n, len(when), 10, 5).transpose(0, 2, 1, 3).reshape(n, 10, -1)
    k = a.argmax(2)
    yes = a.max(2) > 0
    idx = 5 * np.arange(10) + k % 5
    dt = np.where(yes, when[k // 5], 999)
    opp = np.where(yes, k % 5, 5)
    pos = row, k // 5, idx
    status = np.where(yes, (s[pos] > 0).astype(int) + 2 * (other[pos] > 0) - 1, 3)
    assert ((dt < t["dt"]) | ~yes).all()
    return dict(dt=dt, opp=opp, status=status)


def events(t, v):
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    with np.load(BANK) as f:
        gun = f["gun"]
    n = len(t["e"])
    dt, opp = v["dt"], v["opp"]
    have = opp < 5
    lag = np.full((n, 10, 5), 999, np.int64)
    before = np.zeros((n, 10, 2), bool)
    lo, hi = np.searchsorted(ev[:, 0], [t["r"], t["r"] + 1])
    for b, (l, h) in enumerate(zip(lo, hi, strict=True)):
        _, tick, i, j, weapon, kind, hp = ev[l:h].T
        delay = tick - t["clock"][b]
        use = (weapon > 0) & (i >= 0) & (delay > 0) & (delay < 160)
        damage = use & (kind == 0) & (j >= 0) & (hp > 0) & (i // 5 != j // 5)
        for col, a, o, good in [(0, i, j, use & (kind == 2)), (1, j, i, damage), (2, i, j, damage)]:
            slot = t["order"][b, a[good]]
            gap = delay[good] - dt[b, slot]
            np.minimum.at(lag[b, :, col], slot, np.where((gap >= 0) & (gap < 32), gap, 999))
            if col:
                same = t["order"][b, o[good]] % 5 == opp[b, slot]
                np.minimum.at(lag[b, :, col + 2], slot, np.where(same & (gap >= 0) & (gap < 32), gap, 999))
                before[b, slot[same & (gap < 0)], col - 1] = True
    fire, hurt, deal, take, give = lag.transpose(2, 0, 1)

    def race(a, b):
        return np.where(have, np.where(np.minimum(a, b) >= 32, 2, (b < a).astype(int)), 3)

    row = np.arange(n)[:, None]
    edge = 5 * np.arange(10) + np.minimum(4, opp)
    kill = gun[row, REV[edge]]
    die = gun[row, edge]
    made = (kill >= dt) & (kill <= 192)
    lost = (die >= dt) & (die <= 192)
    dead = t["dt"] <= 192
    assert not (made & lost).any()
    fate = np.where(have, made.astype(int) + 2 * dead, 4)
    pair = race(give, take)
    turn = race(fire, hurt)
    print(
        "contacts, late, both, HP before, ties",
        have.sum(),
        (have & (dt >= 64)).sum(),
        (v["status"] == 2).sum(),
        before.any(-1).sum(),
        ((give == take) & (give < 32)).sum(),
    )
    print("reaction, damage, fate", np.bincount(turn.ravel()), np.bincount(pair.ravel()), np.bincount(fate.ravel()))
    return dict(
        pair=pair,
        turn=turn,
        fate=fate,
        before=before,
        fire=fire,
        hurt=hurt,
        deal=deal,
        take=take,
        give=give,
        kill=kill,
        die=die,
    )


def main():
    with np.load(FILE) as f:
        t = dict(f)
    screen = sight(t)
    coarse = contact(screen, t, 4)
    with np.load(OLD) as f:
        for k, a in coarse.items():
            np.testing.assert_array_equal(a, f[k])
    v = contact(screen, t, 1)
    fields = dict(e=t["e"], r=t["r"], **v, **events(t, v), eye=screen > 0)
    if LABEL.exists():
        with np.load(LABEL) as f:
            for k, a in fields.items():
                np.testing.assert_array_equal(a, f[k])
    else:
        np.savez(LABEL, **fields)


if __name__ == "__main__":
    main()
