"""Pyromorphite. Does the actual C4 carrier have a route?
Use current possession with the last available pose at a miss.
Absence can indicate a dropped bomb or missing data. Do not infer
where it is. After plant omit possession and its route. Compare the
next living teammate, straight distances and team pressure alone.
"""

import numpy as np
import pandas as pd
from adamitenet16 import align
from mimetitefocus16 import FILE, development, direct, estimate, forms, g, law, load, m, masks, read, roster
from pyromorphitekit16 import FILE as KIT
from pyromorphitescore16 import objective, rotate


def inventory(z, w):
    with np.load(KIT) as f:
        ix = align(f, z)
        c4 = f["c4"][ix] & z["live"] & ~w["post"][:, None]
        kit = f["kit"][ix] & z["live"]
        print("live discrepancies", (f["live"][ix] != z["live"]).sum(), "held", c4.sum(), "kits", kit.sum(), flush=True)
    return c4, kit


def inputs(z, w, core):
    compact = np.c_[core, forms(z, w, core)["only"][0]]
    c4, kit = inventory(z, w)
    sign = np.where(z["u"] < 5, 1.0, -1.0)
    have = c4.any(1)
    clock = ((w["seconds"] - 65) / 50).clip(0, 1)
    absent = ~have & ~w["post"]
    state = np.c_[compact, sign * absent]
    kits = np.c_[state, sign * kit.any(1), sign * kit.sum(1)]
    a = objective(z, w)[0]
    linear = objective(z, w, 1)[0]
    i = np.arange(len(have))
    carrier = c4.argmax(1)
    peer = rotate(z["live"])[i, carrier]

    def reach(x, q):
        v = x[i, q] * have[:, None]
        return np.c_[v, v.max(1)] * sign[:, None]

    real = reach(a, carrier)
    out = dict(
        base=compact,
        state=state,
        kit=kits,
        bomb=np.c_[state, real],
        peer=np.c_[state, reach(a, peer)],
        line=np.c_[state, reach(linear, carrier)],
        time=np.c_[state, real, sign * np.abs(real).max(1) * clock, sign * absent * clock],
        full=np.c_[kits, real],
    )
    return out, absent, have & (peer != carrier)


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    w = load(z)
    core, us, them, a, b = roster(z)
    arms, absent, swap = inputs(z, w, core)
    rows = []
    i, j = np.indices((6, 6)).reshape(2, -1)
    scopes = masks(z, w, us, them)
    scopes.update(absent=np.flatnonzero(absent), swap=np.flatnonzero(swap))
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        mass = law(bank[split + "_none"], z) @ np.eye(11)[j - i + 5]
        pred = {}
        for name, x in arms.items():
            if split != "strict" and name in ("line", "time", "kit"):
                continue
            pred[name] = (mass * estimate(z, cv, x, b - a)).sum(1)
        pred["direct"] = direct(z, cv, arms["bomb"])
        loss = {k: ((p - z["win"]) ** 2)[:, None] for k, p in pred.items()}
        print(split, {k: round(float(v.mean()), 7) for k, v in loss.items()}, flush=True)
        for scope, ix in scopes.items():
            for x, y in [
                ("base", "state"),
                ("state", "kit"),
                ("state", "bomb"),
                ("base", "bomb"),
                ("base", "full"),
                ("peer", "bomb"),
                ("line", "bomb"),
                ("bomb", "time"),
                ("bomb", "full"),
                ("direct", "bomb"),
            ]:
                if x in pred and y in pred:
                    g.summarize(
                        rows, meta.iloc[ix], "brier", split, scope, x + "_vs_" + y, ["win"], loss[x][ix], loss[y][ix]
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "pyromorphitebomb.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
