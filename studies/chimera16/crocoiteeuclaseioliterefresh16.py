"""Latest cached frame strictly before the confirmed contact.
For after-contact replay retrieval only, never a landmark forecast."""

import numpy as np
from crocoiteeuclaseiolitecue16 import FILE as CUE
from crocoiteeuclaseiolitecue16 import OUT, degrees, events, rotate, sample

FILE = OUT / "crocoiteeuclaseioliterefresh-local.npz"
MODES = ("stale", "space", "ready", "react", "move", "wrong", "swap", "lane", "state", "muted")
from crocoiteeuclasemicanet16 import data


def main():
    b = data()
    z = sample()
    with np.load(CUE) as a:
        c = dict(a)
    r = c["row"]
    i = c["focal"]
    j = c["rival"]
    s = b["s"][r]
    rid = c["rid"]
    mates = c["mates"]
    n = np.arange(len(r))[:, None]
    h = 4 + np.minimum((c["lag"].astype(int) - 1) // 8, 4)
    stamp = z["off"][h]
    prev = np.searchsorted(z["off"], stamp - 16)
    np.testing.assert_array_equal(z["off"][prev], stamp - 16)
    np.testing.assert_array_equal(z["hs"][h - 1], stamp)
    np.testing.assert_array_equal(z["hs"][prev - 1], stamp - 16)
    assert (stamp < c["lag"]).all() and stamp.min() >= 0
    before = z["x"][s, prev]
    now = z["x"][s, h]
    alive = b["alive"][r] & (now[:, :, 5] > 0)
    live = alive[n, mates]
    assert not (c["winner"] & ~live).any()
    assert alive[n, i[:, None]].all() and alive[n, j[:, None]].all()
    out = dict(live=live, stamp=stamp)
    hold = now.copy()
    hold[:, :, 3:5] = before[:, :, 3:5]
    a = degrees(now)

    def focus(x):
        return np.exp(-degrees(x) / 25)

    gain = focus(now) - focus(hold)
    motion = focus(hold) - focus(before)
    dist = np.linalg.norm(before[:, :, None, :3] - before[:, None, :, :3], axis=-1)
    here = np.linalg.norm(now[:, :, None, :3] - now[:, None, :, :3], axis=-1)
    clock = (100 * rid[:, None] + np.arange(10)) * 10**7 + z["t"][s, None] + stamp[:, None]
    count = events(z)
    perm = rotate(alive)
    line = z["view"][s, h - 1] & (now[:, :, 14, None] <= 0)
    seen = z["view"][s, prev - 1] & (before[:, :, 14, None] <= 0) & (degrees(before) <= 55)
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
        if mode in ("state", "muted"):
            fields[16:] = [
                np.broadcast_to(value, (len(r), 4))
                for value in [
                    now[n, i[:, None], 5] / 100,
                    now[n, v, 5] / 100,
                    a[n, i[:, None], v] / 180,
                    a[n, v, i[:, None]] / 180,
                    line[n, i[:, None], v],
                    line[n, v, i[:, None]],
                    now[n, v, 14] > 0,
                    now[n, i[:, None], 14] > 0,
                ]
            ]
        x = np.stack(fields, -1)
        if mode == "muted":
            x[..., 10:16] = 0
        x[
            ...,
            {"pad": 0, "near": 1, "space": 4, "ready": 10, "mute": 13, "lane": 24, "state": 24, "muted": 24}.get(
                mode, 16
            ) :,
        ] = 0
        return (x * live[..., None]).astype("f")

    for key in MODES:
        out["x_" + key] = c["x_react"] * live[..., None] if key == "stale" else build(key)
    print(
        "updated",
        np.sum(stamp > 0),
        "fewer live",
        (c["live"] & ~live).sum(),
        "median age",
        np.median((c["lag"] - stamp)[c["unique"]]),
    )
    np.testing.assert_array_equal(out["x_react"][stamp == 0], out["x_stale"][stamp == 0])
    assert all(np.isfinite(x).all() for x in out.values())
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
