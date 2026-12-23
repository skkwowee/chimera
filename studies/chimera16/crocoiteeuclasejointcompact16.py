"""Strong direct baseline retaining each side's nearest actors to the boundary."""

import numpy as np
from crocoiteeuclasejointteam16 import CUT, ROOT, ROUTE, WALL, data, development, fit, g, sample, torch

FILE = ROOT / "crocoiteeuclasejointcompact-local.npz"


def inputs():
    a, _ = data()
    with np.load(ROUTE) as b, np.load(WALL) as w:
        route = b["route"][:, :4, :, :, 0]
        hp = b["hp"][:, 2]
        aim = w["line"][:, :4] * np.exp(-w["angle"][:, :4] / 15)
    k, side, p = np.indices((len(hp), 2, 2)).reshape(3, -1)

    def make(mode):
        cols = [side, a["before"]]
        for team in (side, 1 - side):
            r = k[:, None]
            site = p[:, None]
            slot = 5 * team[:, None] + np.arange(5)
            current = route[r, 2, slot, site]
            start = route[r, 0, slot, site]
            end = route[r, 3, slot, site]
            inside = current >= CUT
            step = end - current
            enter = (~inside) & (end >= CUT)
            leave = inside & (end < CUT)
            health = hp[r, slot] / 100
            risk = aim.max(1).max(1)[r, slot]
            if mode == "still":
                enter = enter & False
                leave = leave & False
                step = step * 0
                start = current
            if mode == "noaim":
                risk = risk * 0
            cols.extend(
                [inside.sum(1), enter.sum(1), leave.sum(1), (risk * inside).max(1), risk.max(1), (health > 0).sum(1)]
            )
            for mask in (inside, (~inside) & (health > 0)):
                gap = np.abs(current - CUT)
                best = np.where(mask, gap, 10).argmin(1)
                for v in (gap, step, current - start, health, risk):
                    cols.append(v[np.arange(len(k)), best] * mask.any(1))
        return np.column_stack(cols).astype("f")

    return a, make


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = inputs()
    i = a["s"][np.repeat(a["q"], 4)]
    xx = {k: make(k) for k in ("full", "still", "noaim")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, x in [*xx.items(), ("repeat", xx["full"])]:
            a[split + "_" + mode] = fit(x, a["y"], tr[:, i], te[:, i], 1103 if mode == "repeat" else 1109, True).sum(0)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
