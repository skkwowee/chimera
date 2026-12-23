"""Compare nested direct, role-conditioned and marginal estimates."""

import numpy as np
import pandas as pd
from crocoiteeuclaseopalscore16 import losses, score
from crocoiteeuclasequartzprice16 import FILE, OUT, SPLITS, load


def main():
    b, z, d, plan = load()
    rows = []
    with np.load(FILE) as f:
        for split in SPLITS:
            key = split + "_"
            pred = {k[len(key) :]: f[k] for k in f if k.startswith(key)}
            for name in ("multi", "mix", "repeat", "split"):
                pred["blend" + name] = (pred[name] + pred["integrated"]) * 0.5
            val = {k: losses(b["win"], v) for k, v in pred.items()}
            for ref in ("direct", "integrated", "mix", "multi"):
                score(rows, d, {"all": plan["all"]}, split, "nested", val, ["win", "nll"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasequartzscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
