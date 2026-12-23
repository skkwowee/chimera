"""Fixed temperature checks on conditional decisiveness. No fitted calibration."""

import numpy as np
import pandas as pd
from crocoitespodumenesplice16 import FILE, NET, OUT, development, models, parts, sample, score, units
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(NET) as b:
        q, s, y = a["q"], a["s"], a["y"]
        mask = y[:, 7] > 0
        q = q[mask]
        truth = y[mask, :3].sum(1)
        groups = units(dict(r=z["r"][s]), q, dict(engaged=q >= 0))
        w = 1 / np.bincount(q)[q]
        w /= w.sum()
        for split in ("strict", "teams", "maps"):
            pp = models(a, b, split)
            values = {}
            for name in ("flats", "trees"):
                p = parts(pp[name][mask])[:, 1]
                values[name] = p
                for scale in (0.5, 0.75, 0.9, 1.1, 1.25):
                    values[name + str(scale)] = expit(scale * logit(p.clip(1e-7, 1 - 1e-7)))
            costs = {k: ((p - truth) ** 2)[:, None] for k, p in values.items()}
            before = len(rows)
            score(rows, d, groups, split, "temperature", costs, ["decisive"], "trees")
            for r in rows[before:]:
                for side, k in (("one", r["design"].split("_vs_")[0]), ("two", "trees")):
                    p = values[k]
                    r[side + "_auc"] = roc_auc_score(truth, p, sample_weight=w)
                    r[side + "_mean"] = w @ p
                    r[side + "_ece10"] = np.abs(
                        np.bincount(np.minimum((10 * p).astype(int), 9), weights=w * (p - truth))
                    ).sum()
                r["observed"] = w @ truth
    pd.DataFrame(rows).to_csv(OUT / "crocoitespodumenecal.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
