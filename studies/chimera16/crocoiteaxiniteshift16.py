"""Fixed updates to the earlier combat probability. Evaluate once
at first loss, with no fitted second stage or future observations."""

import numpy as np
import pandas as pd
from crocoiteaxinitecast16 import FILE as CAST
from crocoiteaxinitecast16 import RAW
from crocoiteaxinitereturn16 import FILE, development, sample
from crocoitebondscore16 import OUT, score, units
from crocoitekyaniteprice16 import FILE as PRICE
from scipy.special import expit, logit


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(CAST) as c, np.load(RAW) as b, np.load(PRICE) as f:
        s = a["s"]
        q = c["q"]
        keep = a["j"] == 1
        np.testing.assert_array_equal(q, a["q"][keep])
        sign = np.where(c["u"] < 5, 1.0, -1.0)
        y = f["y"][q]
        x = b["x"]
        delta = x[q, c["j"] + 1, :, 5].clip(0, 100) - x[q, 0, :, 5].clip(0, 100)
        side = np.where(np.arange(10) < 5, 1.0, -1.0)
        hp = delta @ side / 100
        lives = ((x[q, c["j"] + 1, :, 5] > 0).astype(float) - (x[q, 0, :, 5] > 0)) @ side
        groups = units(dict(r=z["r"][s]), q, dict(all=q >= 0, changed=(delta != 0).any(1)))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            base = logit(f[key + "combat"][q].clip(1e-8, 1 - 1e-8))
            diffs = dict(zero=hp * 0, hp=hp, lives=lives, half=0.5 * hp, small=0.25 * hp, back=-0.5 * hp)
            for name in ("full", "base", "mute", "static"):
                p = a[key + name][keep]
                edge = sign * (p[:, 2] - p[:, 3])
                diffs[name] = 0.5 * hp + 0.25 * edge
            for ref in ("zero", "half"):
                score(
                    rows,
                    d,
                    groups,
                    split,
                    ref,
                    {k: (expit(base + v) - y)[:, None] ** 2 for k, v in diffs.items()},
                    ["win"],
                    ref,
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteaxiniteshift.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
