"""Source-specific pre-read events crossed with subsequent aim and position.
Only sounds ending at +16 may explain movement from +16 through +32."""

import numpy as np
from crocoiteagatenet16 import rotate
from crocoiteazuriteduel16 import degrees
from crocoitefeedten16 import events
from crocoitekyanitenet16 import FILE as NET
from crocoitekyanitenet16 import ROOT, build, development, fit, g, sample, torch

FILE = ROOT / "crocoitekyanitereact-local.npz"


def response(z, a, plain=False):
    s = a["s"]
    q, u, v = a["q"], a["u"], a["v"]
    perm = rotate(a["live"])
    clock = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]
    count = events(z)
    x = z["x"][s, 6]
    end = z["x"][s, 8]
    start = degrees(x)
    last = degrees(end)

    def role(p, w):
        gap = np.linalg.norm(x[q, p, :3] - x[q, w, :3], axis=1)
        change = gap - np.linalg.norm(end[q, p, :3] - end[q, w, :3], axis=1)
        theta = start[q, p, w]
        turn = (theta - last[q, p, w]).clip(-45, 45) / 45
        focus = np.exp(-last[q, p, w] / 8) - np.exp(-theta / 8)
        seen = z["view"][s[q], 5, p, w] & (theta <= 45) & (x[q, p, 14] <= 0)
        move = np.c_[turn, focus, change.clip(-100, 100) / 100]

        def features(mode):
            actor = perm[q, w] if mode == "wrong" else w
            t = 0 if mode == "early" else 16

            def cue(key, scale):
                return (count(key, t - 16, t, clock)[q, actor] > 0) * np.exp(-gap / scale)

            step = cue("step", 500)
            shot = cue("shot", 1300)
            if mode in ("quiet", "state", "vision"):
                step *= 0
                shot *= 0
            if mode == "step":
                shot *= 0
            if mode == "shot":
                step *= 0
            mask = np.c_[step, shot, seen]
            if mode in ("state", "quiet"):
                mask *= 0
            interaction = mask[:, :, None] * move[:, None, :]
            if mode == "event" or (plain and mode != "both"):
                interaction *= 0
            return np.c_[move, mask, interaction.reshape(len(q), -1)]

        return features

    left, right = role(u, v), role(v, u)

    def design(mode):
        r = np.c_[left(mode), right(mode)]
        if mode == "quiet":
            r *= 0
        return r

    return design


def main(plain=False, output=FILE):
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = build(z)
    s = a["s"]
    with np.load(NET) as f:
        np.testing.assert_array_equal(s, f["s"])
        y = f["target"]
    out = dict(s=s)
    base = make("mute")[:, :-48]
    design = response(z, a, plain)
    rays = make("mute")[:, -12:]
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("quiet", "state", "vision", "both", "step", "shot", "wrong", "early", "event"):
            if plain and mode == "quiet":
                continue
            x = np.c_[base, rays, design(mode)].astype("f")
            assert np.isfinite(x).all()
            out[split + "_" + mode] = fit(x.reshape(len(s), 40, -1), y, tr[:, s], te[:, s], 659 if plain else 653)
            print(split, mode, flush=True)
    np.savez(output, **out)


if __name__ == "__main__":
    main()
