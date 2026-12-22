"""Kyanite. Strict count Brier for Link vs Jasper Both. Spectator only."""

import numpy as np
import pandas as pd
from jaspergate16 import path as original
from jasperprice16 import bootstrap, counts, development, joint, read, targets
from kyanitelink16 import MAIN, OUT, SPLITS, TEST, load, path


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
            add(k, *joint(z, p))
            results[k]["first"] = ((first - p[:, :, :11].mean(0)) ** 2).sum(1)
        p = read(z, original(s, "both"))
        add("both", *joint(z, p))
        results["both"]["first"] = ((first - p[:, :, :11].mean(0)) ** 2).sum(1)
        for k, p in bank.items():
            results.setdefault(k, {})["win"] = (p - z["win"]) ** 2
        for k, items in results.items():
            if k == "link":
                continue
            for name, v in items.items():
                bscore = results["link"][name]
                rows.append(
                    dict(split=s, ref=k, metric=name, n=len(v), base=v.mean(), score=bscore.mean(), **stat(v - bscore))
                )
        np.savez(OUT / f"kyanitejoint-{s}-local.npz", r=z["r"], tick=z["tick"], v=z["v"], roll=roll, **bank)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "kyanitejoint.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and metric=='counts'").to_string(index=False))


if __name__ == "__main__":
    main()
