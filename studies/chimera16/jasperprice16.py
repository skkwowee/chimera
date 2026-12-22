"""Jasper. Is dependence needed to value surviving rosters?

Primary strict 36-state Brier for Linked versus the product with
its own marginals. Hold the conversion law fixed. Audit exact sets
using log loss, first death including none, death inside vs outside
the original duel, concurrent losses, and win. Intervals resample
whole series keeping predictions fixed. Privileged replay only.
"""

import numpy as np
import pandas as pd
from ilmenitecross16 import path as shared
from ilmeniteprice16 import bootstrap, counts, development, price
from ilmeniteten16 import path as prior
from jaspernet16 import MAIN, OUT, SPLITS, TEST, load, path, targets


def read(z, file):
    with np.load(file) as f:
        for col in ("r", "tick", "v"):
            np.testing.assert_array_equal(f[col], z[col])
        return f["pred"].astype(float)


def observed(z, p):
    return np.where(z["ten_y"][:, None, :, 2], p, 1 - p).prod(2)


def joint(z, p):
    live = z["ten_live"]
    size = len(live)
    null = counts(live, np.zeros_like(live, dtype=float), z["side"])
    dead = z["ten_y"][:, :, 2]
    law = np.zeros_like(null)
    prob = np.zeros(size)
    death = np.zeros_like(live, dtype=float)
    for row in p:
        a = row[:, :10]
        q = row[:, 11:111].reshape(-1, 10, 10)
        mass = row[:, 10]
        death += np.einsum("ni,nij->nj", a, q)
        prob += (a * observed(z, q)).sum(1) + mass * (~dead.any(1))
        table = counts(live.repeat(10, 0), q.reshape(-1, 10), z["side"].repeat(10)).reshape(size, 10, 36)
        law += np.einsum("ni,nij->nj", a, table) + mass[:, None] * null
    law /= len(p)
    death /= len(p)
    prob /= len(p)
    np.testing.assert_allclose(law.sum(1), 1, atol=2.0e-6)
    np.testing.assert_allclose(law @ np.indices((6, 6)).sum(0).ravel(), (live - death).sum(1), atol=1.5e-5)
    assert not death[~live].any()
    return law, death, prob


def independent(z, death):
    return counts(z["ten_live"], death, z["side"]), death, observed(z, death[:, None])[:, 0]


def main():
    z = load()
    y = z["ten_y"].astype(float)
    live = z["ten_live"]
    ally = np.arange(10)[None, :] // 5 == z["side"][:, None]
    stat = bootstrap(development()[0], z["r"])
    pair = (np.arange(10) == z["v"][:, None]) | (np.arange(10) == z["ten_k"][:, None])
    start = (live & ally).sum(1)
    other = (live & ~ally).sum(1)
    a, b = np.indices((6, 6)).reshape(2, -1)
    first = np.eye(11)[targets(z)]
    print("ties", (((z["ten_death"] == z["ten_death"].min(1)[:, None]).sum(1) > 1) & (first[:, 10] == 0)).sum())
    rows = []
    for s in SPLITS:
        truth, roll, bank = price(z, s, y, ally)
        results = {}
        agents = {}

        def add(k, q, d, prob, truth=truth, results=results, agents=agents, bank=bank, roll=roll):
            score = dict(counts=((truth - q) ** 2).sum(1), exact=-np.log(prob.clip(min=1e-10)))
            for key, mask in dict(death=live, pair=pair, rest=live & ~pair).items():
                score[key] = (((y[:, :, 2] - d) ** 2) * mask).sum(1) / mask.sum(1)
            for key, m in dict(
                both=(start[:, None] > a) & (other[:, None] > b),
                multi=(start + other)[:, None] >= a + b + 2,
                equal=(start[:, None] > a) & ((start - other)[:, None] == a - b),
                wipe=(a == 0) | (b == 0),
            ).items():
                score[key] = (((truth - q) * m).sum(1)) ** 2
            results[k] = score
            agents[k] = d
            bank[k] = (roll * q).sum(1)

        for k in MAIN + (TEST if s == "strict" else ()):
            p = read(z, path(s, k))
            add(k, *joint(z, p))
            if k != "reverse":
                results[k]["first"] = ((first - p[:, :, :11].mean(0)) ** 2).sum(1)
            if k == "linked":
                add("product", *independent(z, agents[k]))
                bank["head"] = p[:, :, -1].mean(0)
        for k, file in [("graph", prior(s, "graph")), ("ilmenite", shared(s, "cross")), ("no_view", prior(s, "blind"))]:
            add(k, *independent(z, read(z, file)[:, :120].reshape(-1, 10, 12)[:, :, 2]))
        for key, sel in [("duel", pair), ("outside", ~pair)]:
            add(key, *independent(z, np.where(sel, agents["linked"], agents["blind"])))
        for k, p in bank.items():
            results.setdefault(k, {})["win"] = (p - z["win"]) ** 2
        for k, items in results.items():
            if k == "linked":
                continue
            for name, v in items.items():
                bscore = results["linked"][name]
                rows.append(
                    dict(split=s, ref=k, metric=name, n=len(v), base=v.mean(), score=bscore.mean(), **stat(v - bscore))
                )
        np.savez(OUT / f"jasperprice-{s}-local.npz", r=z["r"], tick=z["tick"], v=z["v"], roll=roll, **bank)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "jasperprice.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and metric=='counts'").to_string(index=False))


if __name__ == "__main__":
    main()
