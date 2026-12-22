"""Jasper. Does a full pairwise law improve the first-loss model?

Primary strict held joint count Brier versus Linked. Audit exact
probability and moments against CPU enumeration on 49 rows per fit.
Prices and outer folds identical to jasperprice16. Spectator only.
"""

import numpy as np
import pandas as pd
from ilmeniteten16 import path as previous
from jaspernet16 import path as original
from jasperpair16 import MAIN, OUT, SPLITS, TEST, basis, load, path
from jasperprice16 import bootstrap, counts, development, independent, joint, read


def decode(z, p):
    states, terms = basis()
    code = z["ten_y"][:, :, 2].astype(int) @ (1 << np.arange(10))
    live = z["ten_live"]
    eligible = np.flatnonzero(np.arange(len(live)) % 133 == 0)
    for q in p:
        u = q[eligible]
        logits = u[:, 47:-1] @ states.T
        ok = ((~live[eligible]).astype(float) @ states[:, :10].T) == 0
        full = np.exp(logits - u[:, -1, None]) * ok
        np.testing.assert_allclose(full.sum(1), 1, atol=4e-5)
        np.testing.assert_allclose(full @ terms, u[:, :46], atol=4e-5)
    energy = (p[:, :, 47:-1] * states[code][None]).sum(-1)
    prob = np.exp(energy - p[:, :, -1]).mean(0)
    assert (prob <= 1.0001).all()
    death = p[:, :, :10].mean(0)
    sizes = live.reshape(-1, 2, 5).sum(2)
    a, b = np.indices((6, 6)).reshape(2, -1)
    t = sizes[:, 0, None] - a
    ct = sizes[:, 1, None] - b
    idx = np.where(z["side"][:, None] == 0, t * 6 + ct, ct * 6 + t)
    valid = (t >= 0) & (ct >= 0)
    mass = p[:, :, 10:46].mean(0)
    assert not mass[~valid].any()
    law = np.zeros_like(mass)
    row, col = np.nonzero(valid)
    law[row, idx[row, col]] = mass[row, col]
    np.testing.assert_allclose(law.sum(1), 1, atol=2e-5)
    np.testing.assert_allclose(law @ (a + b), (live - death).sum(1), atol=4e-5)
    return law, death, prob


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

    rows = []
    for s in SPLITS:
        truth = counts(live, y[:, :, 2], z["side"])
        with np.load(OUT / f"jasperprice-{s}-local.npz") as f:
            for col in ("r", "tick", "v"):
                np.testing.assert_array_equal(z[col], f[col])
            roll = f["roll"]
        bank = {}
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
            add(k, *decode(z, p))
            if k == "pair":
                add("product", *independent(z, agents[k]))
        add("linked", *joint(z, read(z, original(s, "linked"))))
        add("graph", *independent(z, read(z, previous(s, "graph"))[:, :120].reshape(-1, 10, 12)[:, :, 2]))
        for k, p in bank.items():
            results.setdefault(k, {})["win"] = (p - z["win"]) ** 2
        for k, items in results.items():
            if k == "pair":
                continue
            for name, v in items.items():
                bscore = results["pair"][name]
                rows.append(
                    dict(split=s, ref=k, metric=name, n=len(v), base=v.mean(), score=bscore.mean(), **stat(v - bscore))
                )
        np.savez(OUT / f"jasperexact-{s}-local.npz", r=z["r"], tick=z["tick"], v=z["v"], roll=roll, **bank)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "jasperexact.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and metric=='counts'").to_string(index=False))


if __name__ == "__main__":
    main()
