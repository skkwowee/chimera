"""Measure incremental first-loss information over the HP-adjusted forecast."""

import numpy as np
import pandas as pd
from duelscore16 import evaluate
from hazard16 import GROUP
from history16 import OUT, load_forecasts
from order16 import sequence
from scipy.special import expit, logit


def main():
    dev = load_forecasts()[0]
    seq = sequence()
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"readyorder-{split}-local.npz")["counts"]
        share = ref[:, GROUP[1]].sum(1) / ref[:, GROUP].sum((1, 2))
        health = np.load(OUT / f"duelaudit-{split}-local.npz")

        def direction(x):
            return x[:, 0].sum(1) / x.sum((1, 2))

        hp = logit(share) + logit(direction(health["own"])) - logit(health["masked"][:, 10])
        for profile in ("duelreact", "duelinjury"):
            data = np.load(OUT / f"{profile}-{split}-local.npz")
            q = {key: direction(data[key]) for key in data.files}
            q["hp"] = expit(hp)
            pairs = []
            for key in data.files:
                if key == "actual":
                    continue
                name = "delta_" + key
                q[name] = expit(hp + logit(q["actual"]) - logit(q[key]))
                pairs.extend([(key, "actual"), ("hp", name)])
            rows.extend(dict(profile=profile, **row) for row in evaluate(split, dev, q, seq, pairs))
    pd.DataFrame(rows).to_csv(OUT / "duelresponse.csv", index=False)


if __name__ == "__main__":
    main()
