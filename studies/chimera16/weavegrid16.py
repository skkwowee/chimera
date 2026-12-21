"""All ten players at a fresh injury. Strictly through the injury tick.

Loss indicators, not killer names, define a state at three seconds.
Use lag through round end and retain every early ending. Pair terms
are symmetric, zero on the diagonal and masked to the current roster.
No loss label enters the player, pair or control features.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from gapfresh16 import rotate
from history16 import OUT, development
from rippleaway16 import OPP, changed, prepare
from ripplegrid16 import read

BITS = 2 ** np.arange(10)
SETS = ((np.arange(1024)[:, None] & BITS) > 0).astype(float)
U, V = np.triu_indices(10, 1)
LINKS = SETS[:, U] * SETS[:, V]
COUNT = SETS.reshape(-1, 2, 5).sum(2).astype(int)
CELL = COUNT[:, 0] * 6 + COUNT[:, 1]
DIFF = COUNT[:, 0] - COUNT[:, 1] + 5


def load(t):
    with np.load(OUT / "weavegrid-local.npz") as f:
        g = dict(f)
    for k in ["r", "tick"]:
        np.testing.assert_array_equal(t[k], g[k])
    return g


def make(t, z):
    x = z["x"][:, -1]
    np.testing.assert_array_equal(x, t["now"])
    n = len(x)
    q = np.arange(n)[:, None]
    with np.load(OUT / "ripplekit-local.npz") as f:
        for k in ["r", "tick"]:
            np.testing.assert_array_equal(t[k], f[k])
        item = f["kit"]
        dist = f["dist"][:, :, :, 0].min(1)
    live = z["live"]
    cross = live[:, :, None] & live[:, None, :]
    foe = cross & OPP
    ally = cross & ~OPP & ~np.eye(10, dtype=bool)
    role = np.arange(10)
    victim = role == t["j"][:, None]
    shooter = role == t["i"][:, None]
    involved = victim | shooter
    off = live & ~involved
    turn = changed(z["x"], 5)
    active = item[:, :, 12]
    ready = (active >= 4) & (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    hp = x[:, :, 5] / 100
    gear = x[:, :, 7] / 4500
    pose = x[:, :, :3]
    motion = pose - z["x"][:, 1, :, :3]
    move = np.linalg.norm(motion, axis=2) / 125
    delta = pose[:, None] - pose[:, :, None]
    sep = np.linalg.norm(delta, axis=3)
    sight = z["wall"][:, 1] & ~z["screen"][:, 1] & foe
    range_ = np.exp(-sep / 850)
    near = range_ * foe
    group = range_ * ally
    to = delta / sep.clip(min=1)[:, :, :, None]
    closing = (motion[:, :, None] * to).sum(3) / 125
    closing += closing.transpose(0, 2, 1).copy()
    count = (t["tick"] - t["start"]) / 64
    side = role // 5

    def sum_team(v):
        return (live * v).reshape(n, 2, 5).sum(2)[:, side]

    party = sum_team(live)
    vs = foe.sum(2)
    raw = [
        victim,
        shooter,
        t["own"],
        np.broadcast_to(side, (n, 10)),
        party,
        vs,
        party == 1,
        vs == 1,
        sum_team(hp),
        sum_team(gear),
        np.broadcast_to(np.exp((count[:, None] - 115) / 20), live.shape),
        hp,
        hp < 0.35,
        gear,
        x[:, :, 6] / 100,
        ready,
        active == 4,
        active == 5,
        item[:, :, 0],
        item[:, :, 11],
        turn,
        x[:, :, 10],
        x[:, :, 11],
        x[:, :, 8] <= 2,
        move,
        group.max(2),
        near.sum(2),
        near.max(2),
        np.exp(-dist / 900),
        (near * closing).max(2),
        *(z["past"][:, :, h] for h in [0, 1, 2]),
    ]
    # Use only the previous half-second for cue counts and utility.
    raw.extend([(near * involved[:, None]).max(2), (group * involved[:, None]).max(2)])

    def fields(orientation):
        v = x.copy()
        v[:, :, 3:5] = orientation
        angle = degrees(v)
        coarse = np.exp(-angle / 24) * foe
        tight = np.exp(-angle / 5) * foe
        loaded = (0.25 + 0.75 * ready) * (0.25 + 0.75 * ~turn)
        danger = sight * (0.09 + 0.55 * coarse + 0.36 * tight) * loaded[:, :, None]
        reply = danger.transpose(0, 2, 1)
        relief = group @ danger
        direct = reply * (1 - danger)
        signals = []
        for a in [sight, near * coarse, coarse, tight, danger]:
            signals.extend([a.max(2), a.max(1)])
        signals.extend(
            [
                danger.sum(1),
                direct.max(2),
                (direct / (1 + relief)).max(2),
                (reply * hp[:, None]).max(2),
                (danger * hp[:, None]).max(2),
                (danger * involved[:, None]).max(2),
                (reply * involved[:, None]).max(2),
                ((1 - ready)[:, :, None] * reply).max(2),
                (reply * (1 - hp[:, :, None])).max(2),
                (danger * (1 - reply)).max(2),
                (direct * off[:, :, None]).max(2),
            ]
        )
        faces = np.maximum(coarse, coarse.transpose(0, 2, 1))
        mean = np.maximum(danger, reply)
        shared = danger.transpose(0, 2, 1) @ danger
        same_fight = involved[:, :, None] & involved[:, None, :] & foe
        links = [
            ally,
            group,
            ally * shared,
            ally * (danger @ reply),
            foe,
            near,
            foe * faces,
            foe * mean,
            foe * coarse * coarse.transpose(0, 2, 1),
            foe * danger * reply,
            foe * (sight | sight.transpose(0, 2, 1)),
            same_fight,
            foe & (involved[:, :, None] ^ involved[:, None, :]),
        ]
        edge = np.stack(links, 3).astype("f")
        np.testing.assert_allclose(edge, edge.transpose(0, 2, 1, 3), atol=1e-6)
        assert not edge[:, role, role].any() and not edge[~cross].any()
        return np.stack(signals, 2).astype("f"), edge

    current, edge = fields(x[:, :, 3:5])
    stale, _ = fields(z["x"][:, 1, :, 3:5])
    wrong, _ = fields(x[q, rotate(live), 3:5])
    # Local pair history from the original impact features supplements
    # the shared role model only on the original participants.
    raw.extend([a * t["utility"][:, k, None] for a in [victim, shooter] for k in [0, 3, 4]])
    raw.extend([victim * t["dmg"][:, None] / 100, victim * t["action"][:, 22, None]])
    base = np.stack(raw, axis=2).astype("f")
    assert np.isfinite(base).all() and np.isfinite(edge).all()
    return dict(base=base, edge=edge, current=current, stale=stale, wrong=wrong, live=live, involved=involved)


def main():
    t = read()
    d = development()[0]
    z = prepare(d)
    g = make(t, z)
    loss = t["lag"] <= 192
    assert not (loss & ~g["live"]).any()
    code = loss @ BITS
    np.testing.assert_array_equal(loss, SETS[code])
    np.savez(OUT / "weavegrid-local.npz", r=t["r"], tick=t["tick"], **g)
    rows = []
    for name, mask in dict(all=g["live"], duel=g["involved"], other=z["away"], remote=z["far"]).items():
        for cutoff in [32, 64, 128, 192, 320]:
            m = mask & (t["lag"] <= cutoff)
            per = m.sum(1)
            rows.append(
                dict(
                    scope=name,
                    cut=cutoff,
                    n=mask.sum(),
                    lost=m.sum(),
                    none=(per == 0).sum(),
                    one=(per == 1).sum(),
                    two=(per == 2).sum(),
                    more=(per >= 3).sum(),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "weavegrid.csv", index=False)
    print(df.query("cut==192").to_string(index=False))
    print({k: v.shape for k, v in g.items()})


if __name__ == "__main__":
    main()
