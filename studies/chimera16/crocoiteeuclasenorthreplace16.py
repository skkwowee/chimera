"""Frozen-pose coverage if each possible victim set disappears with no repositioning."""

import numpy as np
from crocoiteeuclasemeritfactor16 import store as merit
from crocoiteeuclasenorthfield16 import coverage, permute, rotate, store


def condense(site, g, live):
    t = site[:, :5] * live[:, :5, None]
    c = site[:, 5:] * live[:, 5:, None]
    best = t.max(1)
    defend = c.max(1)
    gap = best - defend
    pressure = best * (1 - defend)
    cover = (g * live[:, None, None, 5:]).max(3)
    opening = t * (1 - cover)
    return np.c_[
        best.max(1),
        defend.max(1),
        gap.max(1),
        gap.min(1),
        pressure.max(1),
        opening.max((1, 2)),
        opening.sum(1).max(1),
        opening.max(1).min(1),
    ]


def main():
    with np.load(store("nav")) as f:
        z = dict(f)
    with np.load(merit("factor")) as f:
        sets = f["sets"]
        np.testing.assert_array_equal(z["q"], f["q"])
    live = z["live"]
    nav = np.exp(-z["dist"][:, 1, :, :, 0] / 850)
    line = np.exp(-z["dist"][:, 1, :, :, 1] / 850)
    now = coverage(z)
    guard = now["guard"]
    perm = rotate(live)
    r = np.arange(len(live))[:, None]
    # Wrong route assignments retain the player's own site distance and rotate CT coverage only.
    out = {}
    for tag, x, g in (
        ("nav", nav, guard),
        ("line", line, guard),
        ("other", nav, guard[:, :, ::-1]),
        ("wrong", nav, permute(z, guard)),
        ("shot", nav, now["face"]),
        ("reach", nav, now["arrive"]),
    ):
        base = condense(x, g, live)
        diff = []
        for killed in sets:
            h = condense(x, g, live & ~killed.astype(bool))
            diff.append(h - base)
        field = np.stack(diff, 1)
        if tag == "nav":
            out["base"] = base
            out["site"] = field[:, :, :5]
            code = 2 ** np.arange(10)
            order = np.argsort(sets @ code)
            indices = order[np.searchsorted((sets @ code)[order], np.einsum("rj,kj->rk", code[perm], sets))]
            out["shuffle"] = field[r, indices]
        out[tag] = field if tag in ("nav", "line") else field[:, :, 5:]
        print(tag)
    np.savez(store("replace"), **out)


if __name__ == "__main__":
    main()
