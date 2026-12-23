"""Forecast a living player's presence at both anonymous sites.
Order the sites by current route distance, restore physical site IDs at scoring."""

import numpy as np
from crocoiteeuclasecovernet16 import ROOT, development, fit, g, inputs, rotate, sample, torch
from crocoiteeuclasecoverroute16 import FILE as ROUTE

FILE = ROOT / "crocoiteeuclasejointnet-local.npz"
CUT = 0.35


def build(z):
    a, make = inputs(z)
    with np.load(ROUTE) as b:
        k, u = b["k"], b["u"]
        for key in ("q", "j"):
            np.testing.assert_array_equal(b[key][k], a[key])
        np.testing.assert_array_equal(u, a["u"])
        route = b["route"]
        hp = b["hp"]
        out = {key: b[key] for key in ("s", "q", "j", "k", "u")}
    slot = np.arange(10)
    enemy = slot // 5 != u[:, None] // 5
    mate = ~enemy & (slot != u[:, None])
    now = route[k, 2, u, :, 0]
    end = route[k, 4, u, :, 0]
    order = np.argsort(-now, axis=1)

    def sort(v):
        return np.take_along_axis(v, order, axis=1)

    near = sort(now) >= CUT
    future = sort(end) >= CUT
    shifted = near != future
    dead = hp[k, 4, u] <= 0
    out.update(
        order=order,
        near=near,
        future=future,
        dead=dead,
        hp=hp[:, 2],
        y=np.c_[future, shifted, dead, a["y"][:, [1, 2, 5, 6, 10, 11, 13, 14]], sort(end)].astype("f"),
    )
    perm = rotate(hp[:, 2] > 0)

    def design(mode):
        who = perm[k, u] if mode == "wrong" else u
        kind = int(mode == "linear")
        cols = []
        for site in order.T:

            def state(t, site=site):
                x = route[k, t, :, site, kind]
                value = route[k, t, who, site, kind]
                team = x * mate
                other = x * enemy
                context = np.c_[team.max(1), other.max(1), team.sum(1), other.sum(1)]
                if mode == "solo":
                    context *= 0
                return np.c_[value, (value >= CUT), np.abs(value - CUT), context]

            current = state(2)
            cols.append(current)
            for h in (0, 1, 3):
                delta = state(h) - current
                if mode == "still":
                    delta *= 0
                cols.append(delta)
        x = make("static" if mode == "static" else "none" if mode == "solo" else "full")
        return np.c_[x, np.column_stack(cols)].astype("f")

    return out, design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = build(z)
    i = a["s"][a["q"][a["k"]]]
    xx = {k: make(k) for k in ("full", "still", "wrong", "linear", "solo", "static")}
    print(len(i), a["y"].sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, x in [*xx.items(), ("direct", xx["full"]), ("repeat", xx["full"])]:
            y = a["y"].copy()
            if mode == "direct":
                y[:, 5:] = 0
            a[split + "_" + mode] = fit(x, y, tr[:, i], te[:, i], 1061 if mode == "repeat" else 1049, True).sum(0)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
