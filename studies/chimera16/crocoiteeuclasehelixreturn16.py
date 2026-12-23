"""Which rival returns the kill, when, and is the responder lost too?"""

import numpy as np
import pandas as pd
from crocoiteeuclasegarnetwatch16 import probabilities, target
from crocoiteeuclasehelixscore16 import CHAIN, LAW, OUT, PATH, SPLITS, load, models, score


def forecasts(b, v, a, f, c, key):
    bank = models(a, f, key)
    pp = {k: (x[:, 21:26], x[:, 26:31]) for k, x in bank.items()}
    direct, death, _ = probabilities(c[key + "chain"], v)
    pp["chain"] = (direct, direct * death)
    return pp, bank


def costs(pair, reply, lost):
    p, q = pair
    er = p - reply
    el = q - lost
    return np.c_[er.sum(1) ** 2, el.sum(1) ** 2, (er - el).sum(1) ** 2, (er**2).sum(1), ((er - el) ** 2).sum(1)]


def main():
    rows = []
    b, z, d, plan = load()
    v, reply, lost, lag, _ = target(b)
    with np.load(LAW) as a, np.load(PATH) as f, np.load(CHAIN) as c:
        for split in SPLITS:
            pp, bank = forecasts(b, v, a, f, c, split + "_")
            loss = {k: costs(pair, reply, lost) for k, pair in pp.items()}
            times = {}
            for k, x in bank.items():
                cdf = x[:, 35:]
                if cdf.shape[1] == 8:
                    cdf = cdf[:, 1::2]
                if cdf.shape[1] == 1:
                    continue
                err = (cdf - (lag[:, None] <= np.array([32, 64, 96, 128]))) ** 2
                times[k] = np.c_[err, err.mean(1)]
            for ref, others in dict(
                clock=list(loss), chain=["shift", "react", "clock", "quarter", "fixed"], shift=["shift_flat"]
            ).items():
                keys = dict.fromkeys([ref, *others])
                scope = plan if ref == "chain" else {"all": plan["all"]}
                score(
                    rows,
                    d,
                    scope,
                    split,
                    "sequence",
                    {k: loss[k] for k in keys},
                    ["reply", "lost", "held", "named", "held_named"],
                    ref,
                )
                if ref in times:
                    score(
                        rows,
                        d,
                        scope,
                        split,
                        "time",
                        {k: times[k] for k in keys if k in times},
                        ["half", "one", "later", "full", "mean"],
                        ref,
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasehelixreturn.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
