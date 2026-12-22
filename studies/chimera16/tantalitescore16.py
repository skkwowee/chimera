"""Tantalite. Evaluate the lateral projection test at wound +2 seconds.

Primary is hidden pair Brier for Full against Path at equal width.
All other tests exploratory. Per series uncertainty at fixed forecasts.
Trade after first gun death is counted through 1.5 s after that death.
All clocks in the subset stay eligible, including those with no first
shot or a round ending inside the horizon. Development only.
"""

import numpy as np
import pandas as pd
from smithsonitescore16 import FIRE, GPU, OUT, A, B, complete, development, gather, roles, sample, screen, subset
from tantalitefire16 import FILE as MODEL
from tantaliteprice16 import FILE as PRICE


def main():
    z = sample()
    frame = development()[0].iloc[z["r"]]
    hidden = screen(z)
    rows = []
    first = z["edge"]
    pair = (z["src"][:, None] == A) & (z["dst"][:, None] == B)
    truth = pair[:, :, None] & (z["trade"][:, None, None] == np.arange(2))
    quiet = hidden & ~(z["activity"][:, :, 0] < 32).any(1)
    for s in ("strict", "teams", "maps"):
        f = gather(MODEL, z, s)
        f["previous"] = gather(FIRE, z, s)["path"]
        old = gather(GPU, z, s)["direct_edges"]
        rates = gather(PRICE, z, s)
        hit = {k: a[:, :, 0] for k, a in f.items()}
        kill = {k: a[:, :, 1:3] for k, a in f.items() if a.shape[-1] >= 3}
        kill["stage"] = f["full"][:, :, 3:5]
        kill["wide"] = old
        win = {k: (rates["pair"] * complete(a)).sum(1) for k, a in kill.items()}
        win.update(now=rates["base"], blend=(win["full"] + win["wide"]) / 2)
        print(s, {k: round(((v - z["win"]) ** 2).mean(), 7) for k, v in win.items()}, flush=True)
        for tag, h in [("hidden", hidden), ("all", hidden | ~hidden), ("quiet", quiet), ("recent", ~hidden)]:

            def add(task, y, v, primary="full", h=h, tag=tag, s=s):
                subset(rows, z, frame, s, h, tag, task, y, v, [primary])

            add("pair", complete(first), {k: complete(a) for k, a in hit.items()})
            add("win", z["win"], win)
            add("victim", complete(z["death"]), {k: complete(roles(a.sum(2))) for k, a in kill.items()})
            if tag in ("quiet", "recent"):
                continue
            add("event", first.sum(1), {k: a.sum(1) for k, a in hit.items()})
            add("target", complete(roles(first)), {k: complete(roles(a)) for k, a in hit.items()})
            add("traded", z["trade"], {k: a[:, :, 1].sum(1) for k, a in kill.items()})
            add("exchange", complete(truth), {k: complete(a) for k, a in kill.items()})
            if s == "strict":
                for j in range(2):
                    extra = {k: a for k, a in f.items() if a.shape[2] == 12}
                    add("line" + str(j), z["views"][:, :, j], {k: v[:, :, 5 + j] for k, v in extra.items()})
                    add(
                        "lead" + str(j),
                        complete(first * (z["lead"][:, None] <= 32 * (1 + j))),
                        {k: complete(v[:, :, 7 : 8 + j].sum(2)) for k, v in extra.items()},
                    )
    pd.DataFrame(rows).to_csv(OUT / "tantalitescore.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
