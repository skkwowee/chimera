"""Predict which T retrieves C4 first by tick +320, or none. As-of clocks 0,16,32."""

import numpy as np
from crocoiteeuclaseirismotion16 import OUT, SPLITS, fit, heading, project, rotate, sample, torch
from crocoiteeuclaseirisname16 import FILE as NAME
from crocoitefeednet16 import degrees

FILE = OUT / "crocoiteeuclaseirischase-local.npz"


def data():
    b, z, d, active, path = sample()
    with np.load(NAME) as f:
        path.update({k: f[k][active] for k in ("valid", "lag", "slot")})
    return b, z, d, active, path


def inputs(z, path, h):
    s = path["s"]
    i = np.searchsorted(z["off"], h)
    j = np.searchsorted(z["off"], h - 16)
    assert z["off"][i] == h and z["off"][j] == h - 16
    alive = path["live"][:, i]
    live = alive[:, :5]
    age = path["age"] + h
    eligible = (
        path["valid"]
        & (path["lag"] > h)
        & (z["remaining"][s] > h)
        & live.any(1)
        & alive[:, 5:].any(1)
        & (z["plant"][s] > z["t"][s] + h)
    )
    y = path["slot"][:, None] == np.arange(5)
    assert not (y & ~live & eligible[:, None]).any()
    point = path["point"][:, None]
    x = z["x"][s, i]
    now = x[:, :, :3]
    prev = z["x"][s, j, :, :3]
    u = point - now
    face = heading(x)
    direction = path["toward"][:, i]
    line = path["line"][:, i]
    route = path["route"][:, i]

    def progress(step, axis):
        return (project(step, axis) / 64).clip(-1.5, 1.5)

    def velocity(step, axis):
        return np.stack([progress(step, axis), np.linalg.norm(step, axis=-1).clip(0, 96) / 64], 2)

    motion = velocity(now - prev, u)
    frozen = velocity(z["x"][s, 4, :, :3] - z["x"][s, 1, :, :3], point - z["x"][s, 4, :, :3])
    gaze = project(face, u)
    idx = np.arange(len(s))[:, None]
    wrong = rotate(alive)

    def expand(a):
        return np.broadcast_to(a[:, None], live.shape)

    def group(v):
        return np.stack([expand((v[:, :5] * live).max(1)), expand((v[:, 5:] * alive[:, 5:]).max(1))], 2)

    def proximity(dist):
        return np.stack([np.exp(-dist / 750), np.exp(-dist / 180), np.log1p(dist / 400)], 2)

    core = np.stack(
        [
            np.ones_like(line[:, :5]),
            expand(np.exp(-age / 320)),
            expand(age == h),
            expand(live.sum(1) / 5),
            expand(alive[:, 5:].sum(1) / 5),
            x[:, :5, 5] / 100,
        ],
        2,
    )
    direct = np.dstack([core, proximity(line)[:, :5], group(np.exp(-line / 850))])
    nav = np.dstack([direct, proximity(route)[:, :5], group(np.exp(-route / 850))])
    base = np.dstack([nav, gaze[:, :5], project(face, direction)[:, :5]])
    turn = motion[:, :5]
    move = np.dstack([base, turn])
    team = group(motion[:, :, 0].clip(0))
    view = z["view"][s, i - 1] & alive[:, :, None] & alive[:, None, :] & (x[:, :, 14, None] <= 0)
    aim = np.exp(-degrees(x) / 35) * view
    give = aim[:, :5, 5:].max(2)
    take = aim[:, 5:, :5].max(1)
    contact = np.stack([give, take, x[:, :5, 14] > 0], 2)
    models = dict(
        direct=direct,
        nav=nav,
        face=base,
        move=move,
        stale=np.dstack([base, frozen[:, :5]]),
        wrong=np.dstack([base, motion[idx, wrong][:, :5]]),
        route=np.dstack([move, progress(now - prev, direction)[:, :5]]),
        team=np.dstack([move, team]),
        contact=np.dstack([move, team, contact]),
    )
    return eligible, live, y, models


def main():
    b, z, d, active, path = data()
    out = {}
    for h in (0, 16, 32):
        mask, live, y, models = inputs(z, path, h)
        k = str(h) + "_"
        out.update({k + "ix": np.flatnonzero(mask), k + "live": live[mask], k + "y": y[mask]})
        print(h, mask.sum(), y[mask].sum())
        for split in SPLITS:
            tr = b[split + "_tr"][:, active][:, mask]
            te = b[split + "_te"][:, active][:, mask]
            for name, v in models.items():
                if name == "stale" and h == 0:
                    continue
                out[k + split + "_" + name] = fit(v[mask], live[mask], y[mask], tr, te, penalty=5)
            print(split, torch.cuda.max_memory_allocated())
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
