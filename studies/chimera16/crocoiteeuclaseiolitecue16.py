"""Candidate teammates at a pre-contact landmark. Future outcomes select the
conditional study population but are never part of the feature matrix."""

import numpy as np
from crocoiteeuclasejaspercue16 import rotate
from crocoiteeuclasequartzlabel16 import FILE as LABEL
from crocoiteeuclasequartzpath16 import OUT, inputs
from crocoitefeednet16 import degrees, events, sample
from crocoitefeedscore16 import first

FILE = OUT / "crocoiteeuclaseiolitecue-local.npz"
MODES = ("pad", "near", "space", "ready", "react", "move", "wrong", "old", "swap", "mute", "reverse", "lane")


def main():
    b = inputs()
    z = sample()
    with np.load(LABEL) as f:
        r, i, k = np.where(f["early"] | f["late"])
        out = {name: f[name][r, i, k] for name in f.files}
    j = 5 * (1 - i // 5) + k
    s = b["s"][r]
    rid = z["r"][s].astype(np.int64)
    lag = b["give"][r, i, k]
    t = z["t"][s].astype(np.int64) + lag
    _, group = np.unique(np.stack([rid, t, i, j], 1), axis=0, return_inverse=True)
    unique = np.zeros(len(r), bool)
    unique[first(group, lag, out["late"], np.zeros(len(r)))] = True
    mates = 5 * (i[:, None] // 5) + (i[:, None] + np.arange(1, 5)) % 5
    n = np.arange(len(r))[:, None]
    live = b["alive"][r[:, None], mates]
    # Verify first teammate identity and preserve ties as a separate audit flag.
    with np.load(OUT / "popfire-local.npz") as f:
        rr, tt, src, dst, gun, kind, hp = f["events"].T
    valid = (
        np.isin(rr, rid)
        & (gun == 1)
        & (src >= 0)
        & (dst >= 0)
        & (src // 5 != dst // 5)
        & (((kind == 0) & (hp > 0)) | (kind == 1))
    )
    stream = np.r_[
        np.sort((100 * rr[valid].astype(np.int64) + 10 * src[valid] + dst[valid]) * 10**7 + tt[valid]), 10**18
    ]
    clock = (100 * rid[:, None] + 10 * mates + j[:, None]) * 10**7 + t[:, None]
    wait = stream[np.searchsorted(stream, clock, "right")] - clock
    winner = (wait == wait.min(1, keepdims=True)) & (wait <= 64)
    assert not (winner & ~live).any()
    np.testing.assert_array_equal(winner.any(1), out["help"])
    np.testing.assert_array_equal(wait.min(1).clip(max=65), out["allylag"])
    np.testing.assert_array_equal(mates[n[:, 0], winner.argmax(1)][out["help"]], out["firstmate"][out["help"]])
    out.update(
        row=r, focal=i, rival=j, slot=k, lag=lag, rid=rid, t=t, unique=unique, live=live, mates=mates, winner=winner
    )
    print("links", len(r), unique.sum(), "help ties", (winner.sum(1) > 1).sum(), flush=True)
    np.testing.assert_array_equal(z["off"][[1, 4]], [-16, 0])
    np.testing.assert_array_equal(z["hs"][[0, 3]], [-16, 0])
    before = z["x"][s, 1]
    now = z["x"][s, 4]
    hold = now.copy()
    hold[:, :, 3:5] = before[:, :, 3:5]
    a = degrees(now)

    def focus(x):
        return np.exp(-degrees(x) / 25)

    gain = focus(now) - focus(hold)
    motion = focus(hold) - focus(before)
    dist = np.linalg.norm(before[:, :, None, :3] - before[:, None, :, :3], axis=-1)
    here = np.linalg.norm(now[:, :, None, :3] - now[:, None, :, :3], axis=-1)
    clock = (100 * rid[:, None] + np.arange(10)) * 10**7 + z["t"][s, None]
    count = events(z)
    perm = rotate(b["alive"][r])
    line = z["view"][s, 3] & (now[:, :, 14, None] <= 0)
    seen = z["view"][s, 0] & (before[:, :, 14, None] <= 0) & (degrees(before) <= 55)
    busy = (count("take", -16, 0, clock) > 0) | (count("shot", -16, 0, clock) > 0)
    rotation = np.broadcast_to(np.arange(4), live.shape)
    for shift in (3, 2, 1):
        choice = (np.arange(4) + shift) % 4
        rotation = np.where(live & live[:, choice], choice, rotation)
    np.testing.assert_array_equal(np.sort(rotation, 1), np.broadcast_to(np.arange(4), live.shape))
    out.update(
        distance=here[n, mates, i[:, None]],
        range=here[n, mates, j[:, None]],
        angle=a[n, mates, j[:, None]],
        visible=line[n, mates, j[:, None]],
    )

    def build(mode):
        end = -40 if mode == "old" else -16

        def signal(name, scale):
            return (count(name, end - 24, end, clock) > 0)[:, None, :] * np.exp(-dist / scale)

        v = perm[n, j[:, None]] if mode == "wrong" else j[:, None]
        near = np.exp(-out["distance"] / 600)
        close = np.exp(-here[n, mates, v] / 1000)
        aim = np.exp(-a[n, mates, v] / 25)
        ray = line[n, mates, v]
        clear = now[n, mates, 14] <= 0
        turn = {"move": motion, "reverse": -gain}.get(mode, gain)[n, mates, v].clip(min=0)
        if mode == "swap":
            turn = turn[n, rotation]
        step = signal("step", 650)[n, mates, v]
        shot = signal("shot", 1600)[n, mates, v]
        hurt = signal("give", 1600)[n, mates, v]
        fields = [
            near,
            close,
            near * close,
            np.log1p(out["distance"]) / 8,
            clear * aim,
            ray,
            ray * aim,
            ray * aim * near,
            aim * near * (~busy[n, mates]) * clear,
            aim * clear * close,
            turn * clear,
            turn * near,
            turn * seen[n, mates, v],
            turn * step,
            turn * shot,
            turn * hurt,
        ]

        # Crossfire angle at shooter, and the candidate's alignment with the focal player.
        def cosine(u, w):
            return (u * w).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(w, axis=-1)).clip(min=1e-6)

        h = now[n, mates, :3]
        f = now[n, i[:, None], :3]
        enemy = now[n, v, :3]
        fields.extend(
            [
                cosine(h - enemy, f - enemy),
                cosine(f - h, enemy - h),
                line[n, mates, i[:, None]],
                now[n, mates, 5] / 100,
                np.exp(-a[n, v, mates] / 25),
                line[n, v, mates],
                (dist[n, mates, v] - here[n, mates, v]).clip(-80, 80) / 80,
                near * aim,
            ]
        )
        x = np.stack(fields, -1)
        x[..., {"pad": 0, "near": 1, "space": 4, "ready": 10, "mute": 13, "lane": 24}.get(mode, 16) :] = 0
        return (x * live[..., None]).astype("f")

    for key in MODES:
        out["x_" + key] = build(key)
    np.testing.assert_array_equal(out["x_swap"][..., :10], out["x_react"][..., :10])
    assert all(np.isfinite(x).all() for x in out.values())
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
