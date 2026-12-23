"""Forecast occupancy events directly per side and site.
Current relative ordering is shared across every clock-local feature."""

import numpy as np
from crocoiteeuclasejointnet16 import CUT, ROOT, ROUTE, development, fit, g, sample, torch
from crocoiteeuclasepathcast16 import WALL
from crocoitephenakitescore16 import STATE

FILE = ROOT / "crocoiteeuclasejointteam-local.npz"
NAMES = [
    "present",
    "two",
    "lead",
    "empty_defense",
    "contested",
    "live_lead",
    "combined",
    "majority",
    "pair_vs_one",
    "win",
]


def outcomes(a, b, x, y):
    return np.stack(
        [
            a > 0,
            a >= 2,
            a > b,
            (a > 0) & (b == 0),
            (a > 0) & (b > 0),
            x > y,
            (a > b) & (x > y),
            a * 2 > x,
            (a >= 2) & (b <= 1),
        ],
        axis=-1,
    )


def data():
    with np.load(ROUTE) as b, np.load(WALL) as w, np.load(STATE) as st:
        for k in ("q", "j", "s"):
            np.testing.assert_array_equal(w[k], b[k])
        s, q, j = b["s"], b["q"], b["j"]
        np.testing.assert_array_equal(s, st["s"])
        y = st["y"][q]
        route = b["route"][:, :, :, :, 0]
        hp = b["hp"]
        ray = w["line"][:, :4]
        angle = w["angle"][:, :4]
    n = len(q)
    k, side, site = np.indices((n, 2, 2)).reshape(3, -1)

    def counts(time):
        near = (route[:, time] >= CUT).reshape(n, 2, 5, 2).sum(2)
        live = (hp[:, time] > 0).reshape(n, 2, 5).sum(2)
        return outcomes(near[k, side, site], near[k, 1 - side, site], live[k, side], live[k, 1 - side])

    before = counts(2)
    after = counts(4)
    labels = np.c_[after, np.where(side == 0, y[k], 1 - y[k]), before != after].astype("f")
    out = dict(s=s, q=q, j=j, y=labels, before=before)

    def make(mode):
        parts = [side, j[k]]
        for team in (side, 1 - side):
            slots = 5 * team[:, None] + np.arange(5)
            r = k[:, None]
            p = site[:, None]
            now = route[r, 2, slots, p]
            order = np.argsort(-now, axis=1)
            slots = np.take_along_axis(slots, order, axis=1)
            now = route[r, 2, slots, p]
            val = hp[r, 2, slots]
            parts.extend([now, (now >= CUT), val / 100, np.abs(now - CUT), (now >= CUT).sum(1), (val > 0).sum(1)])
            for h in (0, 1, 3):
                step = route[r, h, slots, p] - now
                parts.append(step * 0 if mode == "still" else step)
            eye = ray & (angle <= 45)
            for h in (0, 2, 3):
                v = eye[:, h]
                for vector in (v.any(1), v.any(2)):
                    parts.append(vector[r, slots] if mode != "no_ray" else np.zeros_like(now))
        return np.column_stack(parts).astype("f")

    return out, make


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = data()
    i = a["s"][np.repeat(a["q"], 4)]
    xx = {mode: make(mode) for mode in ("full", "still", "no_ray")}
    print(len(i), a["y"].sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, x in [*xx.items(), ("direct", xx["full"]), ("repeat", xx["full"])]:
            y = a["y"].copy()
            if mode == "direct":
                y[:, 9] = 0
            a[split + "_" + mode] = fit(x, y, tr[:, i], te[:, i], 1087 if mode == "repeat" else 1069, True).sum(0)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
