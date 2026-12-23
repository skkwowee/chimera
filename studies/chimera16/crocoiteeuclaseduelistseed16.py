"""Check robustness across three initialization seeds and clock indices."""

import numpy as np
import pandas as pd
from crocoiteeuclasecuesource16 import FILE as BASE
from crocoiteeuclasecuesource16 import SEEDS
from crocoiteeuclaseduelistscore16 import FILE, GRID, NET, OUT, SPLITS, development, losses, sample, score, units
from crocoiteeuclasefirescore16 import ensemble


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(GRID) as b, np.load(NET) as f, np.load(BASE) as c:
        q, j = a["q"], a["j"]
        plan = units(dict(r=z["r"][a["s"]]), q, dict(all=q >= 0, first=j == 0, second=j == 1, third=j == 2))
        for split in SPLITS:
            key = split + "_"
            pp = {k: f[key + k + "_seed"] for k in ("one", "two", "four", "absolute", "wrong", "independent", "team")}
            pp["base"] = ensemble(c, key, ("clean",))["clean"]
            for i, name in enumerate([*SEEDS, "average"]):
                _, team = losses(a, b, key, {k: (v[i] if i < 3 else v.mean(0)) for k, v in pp.items()})
                score(
                    rows,
                    d,
                    plan if i == 3 else {"all": plan["all"]},
                    split,
                    str(name),
                    {k: v[:, [0, 2, 7]] for k, v in team.items()},
                    ["swing", "actor", "win"],
                    "base",
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseduelistseed.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
