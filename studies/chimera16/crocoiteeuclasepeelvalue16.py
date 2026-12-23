"""Does an explicit response price add to current combat odds?
Use one risk per threat, averaging across actors the threat could engage."""

import numpy as np
import pandas as pd
from crocoiteeuclasebalancescore16 import FILE as DATA
from crocoiteeuclasebalancescore16 import SIDE, pack
from crocoiteeuclasepeelcompare16 import FILE, OUT, PAIR, PAIRS, development, forecasts, limited, sample, score, units
from crocoiteeuclasepeelscore16 import GUN, predictions
from scipy.special import expit


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(DATA) as b, np.load(FILE) as f, np.load(PAIRS) as a, np.load(PAIR) as p, np.load(GUN) as g:
        q = b["q"]
        t = a["r"]
        np.testing.assert_array_equal(q[t], a["q"])
        meta = dict(r=z["r"][b["s"]])
        active = np.bincount(t, minlength=len(q)) > 0
        delayed = np.bincount(t, weights=limited(a), minlength=len(q)) > 0
        groups = units(meta, q, dict(all=q >= 0, active=active, limited=delayed))
        hp = b["hp"]
        win = b["win"]
        enemy = a["rival"]
        sign = -SIDE[enemy]
        count = np.bincount(10 * t + enemy)[10 * t + enemy]

        def total(v):
            return np.bincount(t, weights=v * sign / count, minlength=len(q))

        for split in ("strict", "teams", "maps"):
            key = split + "_"
            base = b[key + "combat"]
            pp = forecasts(a, p, f, key)
            bank = predictions(key, "cover", g)
            move = {k: -pack(b, x[:, 0]) @ SIDE for k, x in bank.items()}
            anchor = move["combined"]
            move["zero"] = anchor * 0
            for name in ("pair", "mix", "full", "direct"):
                remove = pp[name][:, :, 1].sum(1)
                shift = total(remove * hp[t, enemy])
                move[name + "_response"] = shift
                move[name + "_extra"] = anchor + 0.5 * shift
                move[name + "_locked"] = anchor + total(remove * hp[t, enemy] * limited(a))
            early = pp["full"][:, :, 3].sum(1)
            trade = pp["full"][:, :, 5].sum(1)
            move.update(
                early=anchor + total(early), trade=anchor + total(trade), reverse=anchor - 0.5 * move["full_response"]
            )
            loss = {
                k: np.c_[(expit(base + v) - win) ** 2, np.logaddexp(0, base + v) - win * (base + v)]
                for k, v in move.items()
            }
            score(rows, d, groups, split, "value", loss, ["win", "nll"], "combined")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepeelvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
