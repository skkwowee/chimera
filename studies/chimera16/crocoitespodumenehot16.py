"""Score round odds on the first current high-contact forecast.
Risk selection uses the direct head, shared by every comparison."""

import numpy as np
import pandas as pd
from crocoitespodumenevalue16 import FILE, NET, OUT, PRICE, STATE, development, odds, sample, score, units, values
from scipy.special import expit


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as a, np.load(NET) as b, np.load(STATE) as st, np.load(PRICE) as pr:
        s = a["s"]
        q, j = np.where(a["ok"][:, 1:])
        y = st["y"][q]
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            base = odds(pr[key + "combat"])[q] + st["effects"][q, j, 0]
            rates = values(a, b, st, split)
            peak = np.zeros((len(s), 4))
            np.maximum.at(peak, (b["q"], b["j"]), b[key + "direct"][:, 7])
            masks = {}
            for cut in (0.15, 0.30, 0.50, 0.75):
                high = peak[:, 1:] >= cut
                masks[str(cut)] = high[q, j] & (high.cumsum(1)[q, j] == 1)
            groups = units(dict(r=z["r"][s]), q, masks)
            pp = {k: expit(base + rates[k][q, j]) for k in ("current", "safe_now", "kill_now", "secure", "pool")}
            pp["base"] = expit(base)
            score(rows, d, groups, split, "first", {k: ((p - y) ** 2)[:, None] for k, p in pp.items()}, ["win"], "base")
    pd.DataFrame(rows).to_csv(OUT / "crocoitespodumenehot.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
