"""Forecast aim shifts toward a rival's +32 position before sampled
sight or damage, and the subsequent duel. No future pose enters x."""

import numpy as np
from crocoiteagatenet16 import fit, rotate
from crocoiteeuclasenet16 import FILE as PREFIX
from crocoiteeuclasenet16 import LABEL, ROOT, build, degrees, development, g, sample, torch
from crocoitefeedten16 import events
from crocoitelapisraw16 import FILE as RAW

FILE = ROOT / "crocoiteeuclaseturn-local.npz"
NAMES = ["turn", "close", "acquire", "track", "hit", "first", "kill", "untraded", "respond", "blind_turn"]


def labels(a, z):
    q, u, v = a["q"], a["u"], a["v"]
    s = a["s"]
    with np.load(RAW) as f, np.load(LABEL) as b, np.load(PREFIX) as r:
        for item in (f, b, r):
            np.testing.assert_array_equal(s, item["s"])
        x = f["x"][:, :9]
        off = f["off"][:9]
        np.testing.assert_array_equal(off, np.arange(32, 97, 8))
        hit, back = b["hit"], b["back"]
        death = b["kill"]
        live = (x[q, :, u, 5] > 0) & (x[q, :, v, 5] > 0)
        active = live & (off[None] < np.minimum(hit, back)[:, None]) & (off[None] <= z["remaining"][s[q], None])
        initial = degrees(x[:, 0])[q, u, v]
        fixed = x[:, 0].copy()
        theta = []
        for i in range(len(off)):
            fixed[:, :, 3:5] = x[:, i, :, 3:5]
            theta.append(degrees(fixed)[q, u, v])
        frozen = np.column_stack(theta)
        now = b["angle"][:, :9]
        line = b["look"][:, :9]
        prior = line.cumsum(1) == 0
        eligible = r["clean"].ravel() & (initial >= 25)
        turn = (frozen <= initial[:, None] - 20) & active
        close = turn & (frozen <= 15)
        aim = (now <= 15) & line & active

        def when(mask):
            return np.where(mask, off, 999).min(1)

        t = when(turn & prior)
        shifted = t < 999
        acquire = when(aim)
        track = shifted & (acquire < 999) & (t < acquire)
        take = hit < 999
        kill = death < 999
        y = np.c_[
            shifted,
            (close & prior).any(1),
            acquire < 999,
            track,
            take,
            hit < back,
            kill,
            kill & (b["trade"] == 0),
            shifted & take,
            (turn & prior & (x[q, :, u, 14] <= 0)).any(1),
        ]
        return dict(y=y.astype("f"), eligible=eligible, t=t, acquire=acquire, hit=hit, initial=initial)


def cues(z, a):
    q, u, v = a["q"], a["u"], a["v"]
    s = a["s"]
    clock = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]
    count = events(z)
    other = rotate(a["live"])[q, v]

    def make(mode):
        vals = []
        for j in (4, 6, 8):
            x = z["x"][s, j]
            time = z["off"][j] - (16 if mode == "stale" else 0)
            gap = np.linalg.norm(x[q, u, :3] - x[q, v, :3], axis=1)
            w = other if mode == "wrong" else v

            def sound(key, scale, w=w, time=time, gap=gap):
                return (count(key, time - 16, time, clock)[q, w] > 0) * np.exp(-gap / scale)

            step = sound("step", 500)
            shot = sound("shot", 1300)
            if mode in ("mute", "shot"):
                step *= 0
            if mode in ("mute", "step"):
                shot *= 0
            vals.extend(
                [
                    step,
                    shot,
                    count("take", z["off"][j] - 16, z["off"][j], clock)[q, u] > 0,
                    count("shot", z["off"][j] - 16, z["off"][j], clock)[q, u] > 0,
                ]
            )
        return np.column_stack(vals)

    return make


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = build(z)
    src = cues(z, a)
    item = labels(a, z)
    ok = item["eligible"]
    out = {k: v[ok] for k, v in item.items()}
    out.update(s=a["s"], ix=np.flatnonzero(ok), q=a["q"][ok], u=a["u"][ok], v=a["v"][ok], cue=src("full")[ok])
    s = out["s"][out["q"]]
    print(len(s), out["y"].sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "mute", "step", "shot", "wrong", "stale", "base", "solo", "direct"):
            b = make(mode if mode in ("base", "solo") else "mute")
            x = np.c_[b[:, :-48], b[:, -12:], src(mode)].astype("f")[ok]
            y = out["y"].copy()
            if mode == "direct":
                y[:, [0, 1, 2, 3, 8, 9]] = 0
            out[split + "_" + mode] = fit(x, y, tr[:, s], te[:, s], 683, True).sum(0)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
