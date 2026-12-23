"""Fornacite. Score the first injury in ticks 17 through 64.
Earlier injuries count as negatives, including among alert errors.
"""

import numpy as np
import pandas as pd
from carminitescore16 import development, g, m, read, scopes, truth
from fornacitelate16 import FILE


def report(path, out, pairs):
    z, _, bank = read(path)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    live = z["live"]
    actor = np.arange(10) == z["u"][:, None]
    ally = np.arange(10) // 5 == z["u"][:, None] // 5
    from adamitenet16 import k as source
    from johannseniteaudit16 import slot
    from johannsenitenet16 import forward
    from seranditescore16 import e

    at = (100 * z["r"].astype(np.int64)[:, None] + np.arange(10)) * 10**7 + z["t"][:, None]
    lag = forward(source.events(), at, "take")
    y = (lag > 16) & (lag <= 64) & live
    np.testing.assert_array_equal(y, (truth(z)[:, :, 0] - truth(z)[:, :, 4]) > 0)
    rows = []
    first = scopes(z)["first"]
    for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        errors = {
            key.split("_")[1]: (p.astype(float) - y) ** 2 for key, p in bank.items() if key.startswith(split + "_")
        }
        for scope, mask in dict(
            all=live, actor=live & actor, team=live & ally & ~actor, rival=live & ~ally, first=live
        ).items():
            i = first if scope == "first" else np.flatnonzero(mask.any(1))
            scores = {k: ((v * mask).sum(1) / mask.sum(1).clip(min=1))[i, None] for k, v in errors.items()}
            if scope == "all":
                print(split, {k: round(float(v.mean()), 7) for k, v in scores.items()})
            for a, b in pairs:
                if a in scores and b in scores:
                    g.summarize(
                        rows, meta.iloc[i], "brier", split, scope, a + "_vs_" + b, ["hurt"], scores[a], scores[b]
                    )
        for name in ("full", "direct", "base"):
            q = np.where(live, bank[split + "_" + name].astype(float), -1)
            for cut in (0.15, 0.25, 0.35):
                top = q.max(1)
                who = q.argmax(1)
                j = e.first_crossing(z, top, cut)
                if not len(j):
                    continue
                h = who[j]
                hit = y[j, h]
                lead = lag[j, h]
                rows.append(
                    dict(
                        panel="alerts",
                        split=split,
                        scope="all",
                        design=name,
                        n=len(j),
                        cut=cut,
                        eligible=len(first),
                        hits=hit.sum(),
                        false=(~hit).sum(),
                        early=(lead <= 16).sum(),
                        forecast=top[j].mean(),
                        rate=hit.mean(),
                        median_s=np.median(lead[hit]) / 64 if hit.any() else np.nan,
                    )
                )
                if split == "strict" and name == "full" and cut == 0.25:
                    for a in list(j[hit][:2]) + list(j[~hit][:2]):
                        v = meta.iloc[a]
                        print(
                            v["pair"],
                            v["map"],
                            v["round"],
                            z["t"][a],
                            slot(z["u"][a]),
                            slot(who[a]),
                            top[a],
                            lag[a, who[a]],
                        )
    pd.DataFrame(rows).to_csv(m.OUT / (out + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    report(FILE, "fornacitelead", [(k, "full") for k in ("base", "direct", "wrong", "delay")])
