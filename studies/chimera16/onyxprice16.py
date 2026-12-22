"""Onyx. Price opponent-specific exposure forecasts via the frozen roster law.

Common baseline count prices and the separate Nephrite surviving assets
readout. Use only development folds and preserve all clock and actor keys.
"""

import numpy as np
import pandas as pd
from jasperprice16 import bootstrap, counts, development, joint, read
from nephriteprice16 import convert
from onyxnet16 import MAIN, OUT, SPLITS, TEST, at, fraction, load, path
from sumacbuy16 import evaluate


def main():
    z = load()
    live = z["ten_live"]
    ally = np.arange(10)[None, :] // 5 == z["side"][:, None]
    wear = fraction(z)
    d = development()[0].iloc[z["r"]].reset_index(drop=True)
    stat = bootstrap(d, np.arange(len(d)))
    truth = counts(live, z["ten_y"][:, :, 2].astype(float), z["side"])
    rows = []
    for s in SPLITS:
        with np.load(OUT / f"malachiteprice-{s}-local.npz") as f:
            for col in ("r", "tick", "v"):
                np.testing.assert_array_equal(z[col], f[col])
            bank = {"malachite": f["now"], "stock": f["stock"]}
            roll = f["roll"]
        with np.load(OUT / f"nephriteprice-{s}-local.npz") as f:
            for col in ("r", "tick", "v"):
                np.testing.assert_array_equal(z[col], f[col])
            bank.update(prior=f["hazard_kit"], retained=f["full"])
        scores = {}
        for k in MAIN + (TEST if s == "strict" else ()):
            p = read(z, path(s, k))
            if k == "direct":
                bank["direct"] = p[:, :, -1].mean(0)
                continue
            q, death, prob = joint(z, p)
            bank["hazard_" + k] = (q * roll).sum(1)
            hp = at(z, 32)["ten_x"][:, -1, :, 5] / 100
            stay = live & ~z["ten_y"][:, :, 2]
            remain = hp * stay * (1 - wear)
            expected = hp * (1 - death) * (1 - p[:, :, 111:121].mean(0)) * live
            scores[k] = dict(
                counts=((q - truth) ** 2).sum(1),
                death=(((death - z["ten_y"][:, :, 2]) ** 2) * live).sum(1) / live.sum(1),
                exact=-np.log(prob.clip(min=1.0e-10)),
            )
            if k != "nohp":
                scores[k]["remaining"] = ((remain - expected) ** 2).sum(1) / live.sum(1)
            if k == "duel":
                bank.update(convert(z, s, p, q, death, ally, wear))
                np.testing.assert_allclose(bank["old"], bank["hazard_duel"], atol=1.0e-5)
        for k, m in scores.items():
            if k == "duel":
                continue
            for name, a in m.items():
                b = scores["duel"][name]
                rows.append(
                    dict(
                        split=s,
                        policy="spectator",
                        task=name,
                        ref=k,
                        model="duel",
                        scope="all",
                        n=len(d),
                        base=a.mean(),
                        score=b.mean(),
                        **stat(a - b),
                    )
                )
        for scope, m in dict(all=np.ones(len(d), bool), thin=live.reshape(-1, 2, 5).sum(2).min(1) <= 2).items():
            tests = [
                (k, "full")
                for k in bank
                if k != "full" and (scope == "all" or k in ("old", "count", "malachite", "held"))
            ]
            tests.extend(
                [
                    ("old", "count"),
                    ("hazard_padded", "hazard_duel"),
                    ("malachite", "count"),
                    ("prior", "hazard_duel"),
                    ("retained", "hazard_duel"),
                ]
            )
            evaluate(
                rows,
                s,
                "spectator",
                scope,
                d[m],
                z["win"][m].astype(float),
                {k: v[m] for k, v in bank.items()},
                tests,
                np.ones(m.sum()),
            )
        np.savez(OUT / f"onyxprice-{s}-local.npz", r=z["r"], tick=z["tick"], v=z["v"], **bank)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "onyxprice.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and scope=='all' and ref in ('count','old','malachite')").to_string(index=False))


if __name__ == "__main__":
    main()
