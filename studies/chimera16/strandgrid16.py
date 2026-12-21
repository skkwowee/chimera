"""Ten-player interaction features at every regular development clock.

Score future deaths of any cause within five seconds, through round end.
All feature arrays end at the pause. Use observed poses, demo cues,
map-only distances and straight-line motion probes. No injury is required.
Only the label audit uses later events.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from firstrike16 import I, J
from gapvoice16 import steps
from history16 import DEST, OUT, development
from weavegrid16 import U, V

PLAYERS = np.arange(10)
FOE = PLAYERS[:, None] // 5 != PLAYERS // 5


def grid():
    with np.load(OUT / "strandgrid-local.npz") as f:
        return dict(f)


def targets():
    with np.load(OUT / "outcomes-local.npz") as f:
        return f["when"]


def position(d, h):
    x = h[:, -1]
    live = x[:, :, 5] > 0
    post = x[:, :, 13].max(1) > 0
    age = np.zeros(len(d))
    bomb = np.zeros((len(d), 3))
    # Postplant only, never read a future site or delay into the features.
    for (series, demo), idx in d.groupby(["series", "demo"]).indices.items():
        ix = idx[post[idx]]
        if not len(ix):
            continue
        clock = np.load(DEST / "clock_local" / f"{series}_{demo}.npy")
        values = clock[d["round"].to_numpy()[ix] - 1]
        age[ix] = d.seconds.to_numpy()[ix] - values[:, 0] / 64
        bomb[ix] = values[:, 1:]
    assert np.isfinite(age).all() and age.min() >= 0
    with np.load(OUT / "pressgrid-local.npz") as f:
        route = f["dist"][:, :, -1, :, 0]
        c = f["carrier"]
        np.testing.assert_array_equal(f["live"], live)
    close = np.exp(-np.linalg.norm(x[:, :, :3] - bomb[:, None], axis=2) / 900) * post[:, None]
    site = np.exp(-route.min(1) / 900) * ~post[:, None]
    return post, age, c, site, close


def make(d, h):
    n = len(d)
    x = h[:, -1]
    live = x[:, :, 5] > 0
    valid = live[:, :, None] & live[:, None]
    enemy = valid & FOE
    ally = valid & ~FOE & ~np.eye(10, dtype=bool)
    post, age, c, site, close = position(d, h)
    time = d.seconds.to_numpy()
    late = np.exp((time.clip(max=115) - 115) / 16) * ~post
    active = np.load(OUT / "readystate-local.npy", mmap_mode="r")[:, -1]
    ready = (active[:, :, 0] >= 4) & (active[:, :, 1] > 0) & (active[:, :, 2] == 0)
    with np.load(OUT / "pastview-local.npz") as f:
        view = f["possible"][:, -1] & enemy
        recent = f["possible"][:, -4:-1].any(1) & enemy
        blind = f["flash"][:, -1] > 0
        smoke = f["smoke"][:, -1] & enemy
    static = np.load(OUT / "sight-local.npy", mmap_mode="r")[:, -1].any(3) & enemy
    assert not (view & ~static).any()
    pos = x[:, :, :3]
    delta = pos[:, None] - pos[:, :, None]
    dist = np.linalg.norm(delta, axis=3)
    near = np.exp(-dist / 850)
    move = (pos - h[:, -2, :, :3]) / 125
    velocity = np.linalg.norm(move, axis=2)
    bearing = delta / dist.clip(min=1)[:, :, :, None]
    approach = (move[:, :, None] * bearing).sum(3)
    approach = approach + approach.transpose(0, 2, 1)
    angles = degrees(x)
    aim = np.exp(-angles / 20) * enemy
    tight = np.exp(-angles / 5) * enemy
    risk = view * (0.12 + 0.55 * aim + 0.33 * tight) * (0.25 + 0.75 * ready[:, :, None])
    path = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")

    def project(k):
        p = np.zeros_like(dist)
        p[:, I, J] = path[:, :, k].mean((2, 3, 4))
        return np.maximum(p, p.transpose(0, 2, 1)) * enemy

    lane = project(0)
    reverse = project(1)
    shot = np.load(OUT / "fireclock-local.npz")["counts"][:, -1] > 0
    ev = np.load(OUT / "demosound-local.npz")["events"][:, -4:, :, 1]
    move_cue = steps(h, np.arange(n), ev) > 0
    foot = move_cue.any(1) & enemy
    hits = np.load(DEST / "contact_local.npy", mmap_mode="r")[:, -4:].any(1) & enemy
    hp = x[:, :, 5] / 100
    gear = x[:, :, 7] / 5000
    side = PLAYERS // 5

    def total(v):
        return (live * v).reshape(n, 2, 5).sum(2)[:, side]

    def block(cols):
        return np.stack(np.broadcast_arrays(*cols), 2).astype("f")

    state = block(
        [
            side,
            hp,
            hp < 0.35,
            gear,
            x[:, :, 6] / 100,
            c,
            ready,
            active[:, :, 0] == 4,
            blind,
            total(live),
            enemy.sum(2),
            total(hp),
            total(gear),
            time[:, None] / 100,
            post[:, None],
            late[:, None],
            age[:, None] / 35,
            close,
            site,
            x[:, :, 12],
            x[:, :, 10],
            velocity,
            (ally * near).max(2),
            (enemy * near).max(2),
            (enemy * near).sum(2),
            (enemy * near * approach).max(2),
            (enemy * near * approach).sum(2),
        ]
    )
    signals = block([shot, hits.any(1), hits.any(2), foot.any(1), foot.any(2), recent.any(1), recent.any(2)])
    aimdata = block(
        [
            static.any(1),
            view.any(1),
            view.any(2),
            smoke.any(1),
            aim.max(1),
            aim.max(2),
            (aim * near).max(1),
            (aim * near).max(2),
            risk.max(1),
            risk.max(2),
            risk.sum(1),
            (risk * (1 - risk.transpose(0, 2, 1))).max(1),
            risk.max(1) * (1 - hp),
            risk.max(1) * ~ready,
        ]
    )

    def projected(p):
        return block([p.max(2), p.sum(2), (p * aim).max(1), (p * aim).max(2), (p * near).max(1)])

    def either(v):
        return np.maximum(v, v.transpose(0, 2, 1))

    # Symmetric coupling scores are used once per unordered pair.
    shared = risk.transpose(0, 2, 1) @ risk
    joint = [
        ally,
        near * ally,
        ally * shared,
        ally * (risk @ risk.transpose(0, 2, 1)),
        ally * (lane @ lane.transpose(0, 2, 1)),
        enemy,
        near * enemy,
        either(aim),
        either(view),
        either(risk),
        risk * risk.transpose(0, 2, 1),
        lane,
        lane * either(aim),
        lane * ~either(static),
        enemy * either(foot),
        enemy * either(hits),
        enemy * post[:, None, None],
    ]
    for v in joint:
        np.testing.assert_allclose(v, v.transpose(0, 2, 1), atol=1e-6)
    links = np.stack([v[:, U, V] for v in joint], axis=2).astype("f")
    quiet = ~(shot & live).any(1) & ~hits.any((1, 2))
    hidden = ~static.any((1, 2))
    g = dict(
        live=live,
        state=state,
        signals=signals,
        aim=aimdata,
        paths=projected(lane),
        reverse=projected(reverse),
        edge=links,
        hidden=hidden,
        quiet=quiet,
        post=post,
        age=age,
    )
    for k, v in g.items():
        assert np.isfinite(v).all(), k
        print(k, v.shape, np.max(abs(v)), flush=True)
    return g


def main():
    d, h, _, _ = development()
    g = make(d, h)
    live = g["live"]
    lag = targets()
    death = lag > 0
    assert not (death & ~live).any() and lag.max() <= 320
    np.savez(OUT / "strandgrid-local.npz", **g)
    rows = []
    for name, m in dict(
        all=lag[:, 0] >= 0,
        hidden=g["hidden"],
        quiet=g["quiet"],
        cold=g["quiet"] & g["hidden"],
        post=g["post"],
        pre=~g["post"],
    ).items():
        n = death[m].sum(1)
        rows.append(
            dict(
                scope=name,
                n=m.sum(),
                alive=live[m].sum(),
                loss=n.sum(),
                none=(n == 0).sum(),
                one=(n == 1).sum(),
                multiple=(n >= 2).sum(),
                rounds=d.iloc[m][["series", "demo", "round"]].drop_duplicates().shape[0],
            )
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "strandgrid.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
