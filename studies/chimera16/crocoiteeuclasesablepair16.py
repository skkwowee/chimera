"""Within-team matched outcomes after a fresh flash, with pre-event risk controls."""

import numpy as np
import pandas as pd
from crocoiteeuclaseindigocal16 import order
from crocoiteeuclasequilldata16 import events
from crocoiteeuclasesablescore16 import CLOCKS, OUT, baseline, load, local, old, path, score, units


def main():
    b, z, d, _ = load()
    s = b["s"]
    ids, r = np.unique(z["r"][s], return_inverse=True)
    rows = []
    count = events(dict(r=z["r"][s], t=z["t"][s]))
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(local("data")) as f:
        x = dict(f)
    with np.load(old("gradient")) as g:
        rate = g["strict"] * 1.025
    _, gun, times, _, _ = order(b)
    shooter = (gun[:, 0, None] == np.arange(10)) & (times[:, 0, None] <= 128)
    for h in CLOCKS:
        k = str(h) + "_"
        keep = a["ok"] & a[k + "valid"]
        live = a["live"] & keep[:, None]
        _, prior = baseline(rate, h)
        exposed = live & (x[k + "remain"] > 0) & (x[k + "age"] < h) & (x["0_remain"] == 0)
        u, i = np.where(exposed)
        src = x[k + "source"][u, i]
        possible = (live & (x[k + "remain"] == 0) & (x["0_remain"] == 0))[u] & (np.arange(10) // 5 == i[:, None] // 5)
        base = a["0_base"]
        hp = base[:, :, 3]
        risk = np.abs(prior[u] - prior[u, i, None])
        health = np.abs(hp[u] - hp[u, i, None])
        near = np.abs(base[u, :, 9] - base[u, i, 9, None])
        sight = np.abs(base[u, :, 14] - base[u, i, 14, None])
        choice = risk * 6 + health + near + sight
        j = np.where(possible, choice, np.inf).argmin(1)
        good = possible.any(1)
        tight = (
            good
            & (risk[np.arange(len(u)), j] <= 0.04)
            & (health[np.arange(len(u)), j] <= 0.3)
            & (near[np.arange(len(u)), j] <= 0.25)
        )
        enemy = (src >= 0) & (src // 5 != i // 5)
        high = x[k + "remain"][u, i] > 1
        plan = units(
            dict(r=ids),
            r[u],
            dict(
                all=good,
                tight=tight,
                enemy=enemy & tight,
                friendly=(src >= 0) & ~enemy & tight,
                high=tight & high,
                short=tight & ~high,
            ),
        )
        # Outcomes include all eligible rounds, including no shot or a round ending early.
        end = np.minimum(z["remaining"][s], h + 32)[:, None]
        pre = (count("shot", -32, 0) > 0).astype(float)
        fired = count("shot", h, end) > 0
        dealt = count("give", h, end) > 0
        data = np.stack(
            [hp, base[:, :, 9], prior, a["y"], a["y"] - prior, shooter, fired, dealt, pre, fired - pre], axis=2
        )
        score(
            rows,
            d,
            plan,
            "strict",
            k + "fresh",
            dict(exposed=data[u, i], partner=data[u, j]),
            ["hp", "near", "expected", "victim", "residual", "kill", "shot", "give", "pre", "change"],
            "partner",
        )
        print(h, len(u), good.sum(), tight.sum(), (tight & high).sum())
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasesablepair.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
