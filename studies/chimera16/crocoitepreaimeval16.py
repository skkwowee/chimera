"""Measure unconditional and conditional first-damage accuracy.
Only the descriptive winner diagnostic conditions on a later exchange."""

import numpy as np
import pandas as pd
from crocoiteclearancecheck16 import first
from crocoitecontestscore16 import OUT, score, units
from crocoitepreaimcombat16 import FILE as COMBAT
from crocoitepreaimphys16 import FILE as PHYS
from crocoitepreaimstage16 import FILE, development, g, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f, np.load(COMBAT) as b, np.load(PHYS) as c:
        for k in ("s", "w", "p"):
            np.testing.assert_array_equal(f[k], b[k])
            np.testing.assert_array_equal(f[k], c[k])
        s, w, v, give, take, vacant = [b[k] for k in ("s", "w", "v", "give", "take", "vacant")]
        ordered = give != take
        truth = (give < take).astype(float)
        ids, r = np.unique(z["r"][s], return_inverse=True)
        named = dict(all=s >= 0, original=w == v, relief=(w != v) & vacant)
        plan = units(dict(r=ids), r, named)
        diagnostic = units(dict(r=ids), r, {k: m & ordered for k, m in named.items()})
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = {
                key.removeprefix(split + "_"): f[key].astype(float) for key in f.files if key.startswith(split + "_")
            }
            pred = dict(combat=b[split + "_full"][:, 0], physics=c[split + "_full"][:, 0])
            exchange = {}
            winner = {}
            for mode, x in bank.items():
                exchange[mode] = x[:, 0]
                winner[mode] = x[:, 1]
                pred[mode] = x[:, 0] * x[:, 1]
                pred[mode + "_direct"] = x[:, 11]
                pred[mode + "_race"] = x[:, 3:7].sum(1)
                pred[mode + "_mean"] = (pred[mode] + pred[mode + "_direct"] + pred[mode + "_race"]) / 3
                np.testing.assert_allclose(x[:, 2:11].sum(1), 1, atol=1e-5)
            score(
                rows,
                d,
                plan,
                split,
                "forecast",
                {k: ((p - truth) ** 2)[:, None] for k, p in pred.items()},
                ["first"],
                "full",
            )
            score(
                rows,
                d,
                plan,
                split,
                "exchange",
                {k: ((p - ordered) ** 2)[:, None] for k, p in exchange.items()},
                ["ordered"],
                "full",
            )
            score(
                rows,
                d,
                diagnostic,
                split,
                "conditional",
                {k: ((p - truth) ** 2)[:, None] for k, p in winner.items()},
                ["winner"],
                "full",
            )
            for mode in ("base", "full", "full_direct", "full_race", "full_mean"):
                for scope, mask in named.items():
                    for cut in (0.2, 0.3, 0.4, 0.5, 0.6):
                        j = first(z, s, 32, w, pred[mode], mask, cut)
                        if not len(j):
                            continue
                        hit = j[truth[j] > 0]
                        rows.append(
                            dict(
                                panel="alert",
                                scope=scope,
                                split=split,
                                design=mode,
                                cut=cut,
                                n=len(j),
                                possible=len(plan[scope][0]),
                                forecast=pred[mode][j].mean(),
                                hits=len(hit),
                                lead=np.median(give[hit] - 32) if len(hit) else np.nan,
                                beaten=(give[j] > take[j]).sum(),
                            )
                        )
    pd.DataFrame(rows).to_csv(OUT / "crocoitepreaimeval.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
