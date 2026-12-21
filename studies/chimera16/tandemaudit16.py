"""Where does the forecast of the team ahead at the next checkpoint improve?

Use strict held probabilities only. Separate equal rosters, early clocks,
no registered cue for either team, no active sight estimate and recent
combat. A timing control reuses the forecast from the previous pause with
no roster change. It therefore has an earlier horizon too.
"""

import numpy as np
import pandas as pd
from anchorgrid16 import group, labels
from commitjoint16 import data
from commitstrict16 import compare
from history16 import OUT, development
from passagegrid16 import read
from replymix16 import load
from tandemvalue16 import tactical, truth


def main():
    d = development()[0]
    z = labels()
    t = read()
    r = z["r"]
    g, _ = data()
    for obj in (g, t):
        np.testing.assert_array_equal(r, obj["r"])
    bank = {
        k: load("tandem" + k, "strict", r)["direct" if k == "direct" else "full"] for k in ["pace", "flow", "direct"]
    }
    end = load("tandemgrid", "strict", r)["term"]
    sizes = group(z["before"])
    target, valid = truth(z, np.arange(len(r)), t["win"])
    pred = tactical(sizes, bank, end)
    frame = d.iloc[r]
    rd = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    sec = frame.seconds.to_numpy()
    idx = pd.MultiIndex.from_arrays([rd, sec])
    prior = idx.get_indexer(pd.MultiIndex.from_arrays([rd, sec - 5]))
    same = (prior >= 0) & (z["before"] == z["before"][prior]).all(1)
    equal = sizes[:, 0] == sizes[:, 1]
    cue = g["signals"][:, 1]
    seen = cue[:, :, 2].any(1)
    quiet = ~cue.any((1, 2))
    duel = cue[:, :, [4, 5]].any((1, 2))
    live = t["left"] > 15
    y = target["advantage"]
    p = {k: v["advantage"] for k, v in pred.items()}
    p["old"] = p["pace"][prior]
    errors = {k: ((v - y) ** 2).sum(1) for k, v in p.items()}
    rows = []
    for tag, mask in dict(
        all=valid,
        first=sec == frame.groupby(["series", "demo", "round"]).seconds.transform("min").to_numpy(),
        early=sec < 40,
        full=sizes.min(1) == 5,
        equal=equal & live,
        open=live,
        deadline=~live,
        quiet=quiet & live,
        hidden=~seen & ~duel & live,
        combat=duel & live,
        stable=same & live,
    ).items():
        use = mask & valid
        w = np.ones(use.sum()) / use.sum()
        for k in ["direct", "flow", "old"]:
            if k == "old" and tag != "stable":
                continue
            a = errors[k][use]
            b = errors["pace"][use]
            rows.append(
                dict(
                    scope=tag,
                    ref=k,
                    n=use.sum(),
                    base=w @ a,
                    brier=w @ b,
                    gain=w @ (a - b),
                    **compare(frame.iloc[use], a - b, w),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tandemaudit.csv", index=False)
    print(df.query("ref=='direct'").iloc[:, :11].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
