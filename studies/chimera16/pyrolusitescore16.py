"""Pyrolusite. Can shared angles forecast five-second loss sets?

Score on all development preplant readings two seconds after a wound
where any player can answer a nearby shooter. Primary is the 1024-way
summed Brier Ray versus Empty in that subset. Also isolate quiet
responder losses, sets over all readings, win, count and direction.
Refits exclude teams and map separately. The quarter-second movement
proxy and hearing estimates use only past or current demo reports.
"""

import numpy as np
import pandas as pd
from columbitebranch16 import BITS, DIFF, GAIN, IDS
from columbitecompare16 import FILE as DEEP
from columbitescore16 import loss
from pyrolusitecover16 import FILE, OUT, development, gather, labels
from smithsonitescore16 import sample, subset


def main():
    z = sample()
    idx, _ = labels(z)
    frame = development()[0].iloc[z["r"]]
    with np.load(FILE) as f:
        responders = f["responders"]
    h = responders.any(1)
    assert (responders <= z["live"]).all()
    assert h.sum() == 2797 and responders.sum() == 4634
    rows = []
    for s in ("strict", "teams", "maps"):
        p = gather(FILE, z, s)
        a = gather(DEEP, z, s)["deep"]
        p["deep"] = np.c_[a[:, :46], a[:, 71:75]]
        for tag, m in [("eligible", h), ("several", responders.sum(1) >= 2), ("all", h | ~h)]:

            def score(k, y, v, m=m, s=s, tag=tag):
                subset(rows, z, frame, s, m, tag, k, y, v, ["ray"])

            def losses(k, v, s=s, m=m, tag=tag):
                loss(rows, dict(r=z["r"][m]), frame.iloc[m], s, tag + "_" + k, {k: b[m] for k, b in v.items()}, "ray")

            losses("set", {k: a[:, 48] for k, a in p.items()})
            losses("log", {k: a[:, 49] for k, a in p.items()})
            score("win", z["win"], {k: a[:, 46] for k, a in p.items()})
            score("count", np.eye(36)[IDS[idx]], {k: a[:, :36] for k, a in p.items()})
            score("gain", GAIN[idx], {k: a[:, :36] @ np.eye(3)[np.sign(DIFF) + 1] for k, a in p.items()})
            score("person", BITS[idx], {k: a[:, 36:46] for k, a in p.items()})
            if tag != "all":
                losses(
                    "quiet",
                    {
                        k: (((a[:, 36:46] - BITS[idx]) ** 2) * responders).sum(1) / responders.sum(1).clip(1)
                        for k, a in p.items()
                    },
                )
    pd.DataFrame(rows).to_csv(OUT / "pyrolusitescore.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
