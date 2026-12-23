"""Use exactly the same opening training rows for old and current fits."""

import numpy as np
import pandas as pd
from crocoitephenakitescore16 import FIT, OUT, PRICE, STATE, development, odds, sample, score, units
from scipy.special import expit


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(STATE) as a, np.load(FIT) as f, np.load(PRICE) as b:
        s = a["s"]
        q, j = np.where(a["ok"])
        y = a["y"][q]
        groups = units(dict(r=z["r"][s]), q, dict(all=q >= 0, changed=(a["hp"][q, j + 1] != a["hp"][q, 0]).any(1)))
        h, c = a["effects"][q, j, :2].T
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            base = odds(f[key + "old"][q, j])
            held = odds(b[key + "combat"][q])
            fresh = odds(f[key + "fresh"][q, j])
            rates = dict(
                old=base,
                fresh=fresh,
                hp=base + h,
                live=base + c,
                combat=held + h,
                blend=(base + h + fresh) / 2,
                transfer=held + fresh - base,
            )
            costs = {k: (expit(v) - y)[:, None] ** 2 for k, v in rates.items()}
            for ref in ("hp", "combat"):
                score(rows, d, groups, split, ref, costs, ["win"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoitephenakitematch.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
