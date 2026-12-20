"""Split simple aim concentration into source and recipient effects.
All contrasts use T minus CT and subtract the living uniform floor.
Standalone scores normalize each direction separately. Additive components
instead split total concentration linearly via the dot product of centered
total shares and centered directional mass normalized by total mass.
Brier gains are not additive. Carry first quiet signal through +10 seconds
as in gapcarry16 with identical fixed .1 coefficient. Geometry ignores walls.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from gapcall16 import choose
from history16 import OUT, development, load_forecasts
from order16 import interval, weights


def main():
    d = load_forecasts()[0]
    h = development()[1]
    y = d.win.to_numpy()
    w = weights(d)
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    time = d.seconds.to_numpy()
    ref = pd.read_csv(OUT / "gapcarry.csv").query("model=='aim' and mode=='ten'").set_index("split")
    rows = []
    for split in ["teams", "maps"]:
        z = np.load(OUT / f"gaptimely-{split}-local.npz")
        r, e, i, j = [z[k] for k in ("r", "e", "i", "j")]
        x = h[r, -1]
        live = (x[:, :, 5] > 0).reshape(-1, 2, 5)
        floor = live / live.sum(2, keepdims=True)
        near = np.exp(-np.linalg.norm(x[e, i, :3] - x[e, j, :3], axis=1) / 800)
        aim = np.exp(-degrees(x) / 15)
        loads = np.zeros((2, len(r), 10))
        for m, s in enumerate([near * aim[e, i, j], near * aim[e, j, i]]):
            for slot in (i, j):
                np.add.at(loads[m], (e, slot), s)
        loads = loads.reshape(2, len(r), 2, 5)
        total = loads.sum(0)
        mass = total.sum(2, keepdims=True)
        center = total / mass - floor
        components = loads / loads.sum(3, keepdims=True) - floor
        T, C = (components**2).sum(3)
        u, v = (components * loads.sum(3, keepdims=True) / mass * center).sum(3)
        base = (center**2).sum(2)
        bank = dict(
            aim=base[:, 0] - base[:, 1],
            T_only=T[:, 0] - T[:, 1],
            CT_only=C[:, 0] - C[:, 1],
            outgoing=T[:, 0] - C[:, 1],
            incoming=C[:, 0] - T[:, 1],
            add_T=u[:, 0] - u[:, 1],
            add_CT=v[:, 0] - v[:, 1],
            add_out=u[:, 0] - v[:, 1],
            add_in=v[:, 0] - u[:, 1],
        )
        np.testing.assert_allclose(bank["aim"], bank["add_T"] + bank["add_CT"], atol=1e-10)
        np.testing.assert_allclose(bank["aim"], bank["add_out"] + bank["add_in"], atol=1e-10)
        first = choose(rd[r], time[r], np.ones(len(r), bool))
        lookup = np.full(rd.max() + 1, -1)
        lookup[rd[r[first]]] = first
        src = lookup[rd]
        age = time - time[r[src]]
        idx = np.flatnonzero((src >= 0) & (age >= 0) & (age <= 10))
        original = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"].astype(float)
        gains = {}
        for name, s in bank.items():
            p = original.copy()
            p[idx] = np.clip(p[idx] + 0.1 * s[src[idx]], 0, 1)
            gains[name] = (original - y) ** 2 - (p - y) ** 2
        np.testing.assert_allclose(w @ gains["aim"], ref.loc[split, "gain"], atol=1e-9)
        for name, g in gains.items():
            ctrl = dict(T_only="CT_only", outgoing="incoming", add_T="add_CT", add_out="add_in").get(name, "aim")
            contrast = interval(d, w, g - gains[ctrl])
            rows.append(
                dict(
                    split=split,
                    axis=name,
                    windows=len(idx),
                    mean_signal=bank[name][first].mean(),
                    sd=bank[name][first].std(),
                    control=ctrl,
                    delta=contrast["gain"],
                    delta_low=contrast["lower"],
                    delta_high=contrast["upper"],
                    **interval(d, w, g),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapaxis.csv", index=False)
    print(out.round(7).to_string(index=False))


if __name__ == "__main__":
    main()
