"""Scorodite. Read each wound at impact, +8 and +16 ticks.

Reuse Rhodonite's development-only cohort and live-pair requirement.
Stop revisiting a wound at plant, round end or either death. Absolute
endpoint +128 after injury. For each side offer five possible gun
killers of the opposite endpoint plus a residual cause (other damage,
friendly or unavailable killer). Order by first death of the two, ties
go to wounded first. A trade requires a distinct live ally to gun down
that first killer within 96 ticks and by the endpoint. The two duelists
can both die without any such trade. Labels include all future events
through round end, only prefixes enter the design. Spectator use only.

Relative to each endpoint estimate supporting alignment and changes in
aim, speed and exposure, crouch, ammo, shots, reported flash and smoke.
Project ±48 units to the side and along/reverse the last 8 ticks of
motion, with static wall tests. Approximate sound bearings from steps
and shots in three bins, excluding same-channel nearby friendlies.
Use sampled bin locations (oldest clipped at injury minus 16 ticks), assume fixed ranges and ignore
occlusion. Missing sound acts as silence. No perception is observed.
"""

import numpy as np
from rhodonitecue16 import ID, OUT, context, degrees, eye, load, probes, state

FILE = OUT / "scoroditebank-duels-local.npz"
AGES = (0, 8, 16)
ENDS = (8, 16, 32, 64, 128)


def read():
    with np.load(FILE) as f:
        return dict(f)


def sounds(z, e, age):
    tick = z["tick"] + age
    rr, tt, src, _, gun, kind, _ = e.astype("i8").T
    key = (z["r"][:, None] * 10 + ID) * 10**7 + tick[:, None]
    idx = 2 + age // 8
    cur = z["x"][:, idx]
    parts = []
    for ok, radius in ((kind == 3, 1100), ((kind == 2) & (gun == 1), 2000)):
        seq = np.sort(((rr * 10 + src) * 10**7 + tt)[ok & (src >= 0)])
        last = key - seq[(np.searchsorted(seq, key + 1) - 1).clip(0)]
        if radius == 2000:
            z["age" + str(age)] = np.where((last >= 0) & (last < 32), last, 64)
            z["n" + str(age)] = np.searchsorted(seq, key + 1) - np.searchsorted(seq, key - 31)
        blocks = []
        for h in range(3):
            end = key - 8 * h
            emit = np.searchsorted(seq, end + 1) > np.searchsorted(seq, end - 7)
            old = z["x"][:, max(0, idx - 1 - h)]
            live = old[:, :, 5] > 0
            delta = old[:, None, :, :3] - old[:, :, None, :3]
            close = (np.linalg.norm(delta, axis=-1) <= radius) & emit[:, None] & live[:, None] & live[:, :, None]
            same = ID[:, None] // 5 == ID // 5
            cue = close & ~same & ~(close & same).any(2, keepdims=True)
            angle = np.arctan2(delta[..., 1], delta[..., 0])
            then = np.cos(angle - np.deg2rad(old[:, :, None, 3]))
            now = np.cos(angle - np.deg2rad(cur[:, :, None, 3]))
            blocks.append(
                np.stack([emit, cue.any(2), (cue * now).max(2), (cue * (-now)).max(2), (cue * (now - then)).max(2)], -1)
            )
        parts.append(np.concatenate(blocks, -1))
    return np.concatenate(parts, -1)


def label(z, e, age):
    u = np.arange(len(z["r"]))
    actors = np.c_[z["i"], z["j"]]
    lag = z["pair"]
    first = lag.min(1)
    side = lag.argmin(1)
    target = actors[u, 1 - side]
    src = z["killer"][u, target]
    shot = e[(e[:, 5] == 1) & (e[:, 4] == 1) & (e[:, 2] >= 0) & (e[:, 3] >= 0) & (e[:, 2] // 5 != e[:, 3] // 5)]
    key = np.unique(shot[:, 0] * 10 + shot[:, 3])
    gun = np.isin(z["r"] * 10 + target, key) & (first <= 128) & (src >= 0)
    fall = z["lag"][u, src]
    back = z["killer"][u, src]
    trade = (
        gun
        & np.isin(z["r"] * 10 + src, key)
        & (fall > first)
        & (fall <= np.minimum(first + 96, 128))
        & (back >= 0)
        & (back != target)
        & (z["lag"][u, back] > fall)
    )
    live = z["x"][:, 2 + age // 8, :, 5] > 0
    others = np.where((actors[:, :, None] // 5 == ID // 5) & (actors[:, :, None] != ID), ID, 10)
    order = np.concatenate([actors[..., None], np.sort(others, axis=2)[..., :4]], 2)
    use = live[u[:, None, None], order]
    gun &= live[u, src]
    match = (src[:, None, None] == order) & gun[:, None, None]
    assert (match.sum((1, 2)) == gun).all()
    which = np.concatenate([match, np.broadcast_to(~gun[:, None, None], (len(u), 2, 1))], -1)
    code = which & (side[:, None, None] == np.arange(2)[:, None]) & (first[:, None, None] <= 128)
    assert (code.sum((1, 2)) == (first <= 128)).all()
    assert (first > age).all()
    assert not (code[:, :, :5] & ~use).any()
    return dict(order=order, use=use, code=code, trade=trade)


def features(z, age, sound, pack):
    row = np.arange(len(z["r"]))
    u = row[:, None]
    ix = 2 + age // 8
    x = z["x"][:, ix]
    prev = z["x"][:, ix - 1].copy()
    prev[prev[:, :, 5] <= 0] = x[prev[:, :, 5] <= 0]
    seen, wall = probes(z, z["frame"], x, prev)
    target = np.where(z["own"], z["i"][:, None], z["j"][:, None])
    mate = np.where(z["own"], z["j"][:, None], z["i"][:, None])

    def relative(a):
        return a[u, ID, target]

    sight = relative(seen)
    a = relative(degrees(x))
    prior = relative(degrees(prev))
    shift = eye(x)[u, target] - eye(x)
    yaw, pitch = np.deg2rad(x[:, :, 3:5]).transpose(2, 0, 1)
    ray = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)
    depth = (ray * shift).sum(-1)
    error = np.linalg.norm(shift - depth[..., None] * ray, axis=-1)
    ready = (x[:, :, 9] == 0) & (x[:, :, 8] > 0)
    flash = x[:, :, 14] > 0
    recent = np.exp(-z["age" + str(age)] / 8)
    focus = np.exp(-a / 5)
    lock = sight * np.maximum(focus, np.exp(-error / 15) * (depth > 0))
    near = np.linalg.norm(x[:, :, :3] - x[u, mate, :3], axis=2)
    speed = x[:, :, :3] - prev[:, :, :3]
    velocity = np.linalg.norm(speed[:, :, :2], axis=2)
    dynamic = np.stack(
        [
            velocity,
            speed[..., 2],
            prior,
            np.exp(-prior / 5),
            np.exp(-prior / 18),
            focus - np.exp(-prior / 5),
            sight * (focus - np.exp(-prior / 5)),
            velocity < 10,
            lock * (velocity < 10),
            lock * ready * (velocity < 10),
            (shift * speed).sum(-1) / np.linalg.norm(shift, axis=-1).clip(1),
        ],
        -1,
    )
    activity = np.stack(
        [
            x[:, :, 5],
            x[:, :, 6],
            x[:, :, 7],
            x[:, :, 8].clip(0, 8),
            ready,
            x[:, :, 10],
            x[:, :, 11],
            flash,
            recent,
            z["n" + str(age)],
            a,
            np.exp(-a / 16),
            focus,
            np.exp(-error / 15) * (depth > 0),
        ],
        -1,
    )
    loc = np.stack([near, np.exp(-near / 600), np.linalg.norm(shift, axis=-1), shift[..., 2], sight], -1)
    relation = np.stack([lock, lock * ready, lock * ready * ~flash, lock * recent, recent * sight], -1)
    base, local = context(z)
    resources = state(z, age, x)
    shared = np.c_[base, local, resources]
    dup = np.broadcast_to(shared[:, None, :], (len(x), 2, shared.shape[1]))
    sides = np.broadcast_to(np.eye(2), (len(x), 2, 2))
    phase = np.broadcast_to(np.eye(3)[age // 8], (len(x), 2, 3))
    info = np.concatenate([dup, sides, phase], -1)

    def arrange(a):
        return a[row[:, None, None], pack["order"]]

    return dict(
        info=info,
        wall=wall,
        loc=arrange(loc),
        activity=arrange(activity),
        dynamic=arrange(dynamic),
        relation=arrange(relation),
        sound=arrange(sound),
    )


def main():
    d, t = load()
    e = np.load(OUT / "popfire-local.npz")["events"]
    out = []
    for age in AGES:
        keep = (t["pair"] > age).all(1)
        if age:
            keep &= (t["remaining"] > age) & (t["tick"] + age < t["plant"])
            now = t["x"][:, 2 + age // 8, :, 5] > 0
            expected = (t["now"][:, :, 5] > 0) & (t["lag"] > age)
            keep &= (now == expected).all(1)
        z = {k: v[keep] for k, v in t.items()}
        frame = d.iloc[z["r"]].reset_index(drop=True)
        frame["seconds"] = (z["tick"] + age - z["start"]) / 64
        z["frame"] = frame
        pack = label(z, e, age)
        sound = sounds(z, e, age)
        if age != 8:
            for k in ["age", "n"]:
                np.testing.assert_array_equal(z[k + str(age)], t[k + str(age)][keep])
        data = features(z, age, sound, pack)
        assert all(np.isfinite(a).all() for a in data.values())
        print(age, len(frame), pack["code"].sum(), pack["trade"].sum(), flush=True)
        out.append(
            dict(
                **pack,
                **{k: a.astype("f") for k, a in data.items()},
                idx=np.flatnonzero(keep),
                age=np.full(len(frame), age),
                **{k: z[k] for k in ["r", "tick", "i", "j", "pair", "win"]},
            )
        )
    np.savez_compressed(FILE, **{k: np.concatenate([o[k] for o in out]) for k in out[0]})


if __name__ == "__main__":
    main()
