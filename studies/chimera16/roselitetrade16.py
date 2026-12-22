"""Roselite. Does knowing which duel might happen improve trade forecasts?

All eligible development misses, plus first per round and first after
a kill. Score any reply, name including none, and the opening pair.
Conditional identity checks use only observed trades as a diagnostic.
Compare the Serandite two-sided deaths forecast times its fitted
conditional trade rate. Series uncertainty fixes held predictions.
"""

import numpy as np
import pandas as pd
from roselitechain16 import FILE, targets
from seranditescore16 import FILE as PRIOR
from seranditescore16 import development, g, m, read, scopes, sequence


def previous(z, cv, p, trade, dead):
    ally = np.arange(10) // 5 == z["u"][:, None] // 5
    core = np.c_[z["core"], z["margin"], (z["live"] & ally).sum(1), (z["live"] & ~ally).sum(1)]
    both = dead[:, :5].any(1) & dead[:, 5:].any(1)
    out = np.zeros(len(p))
    for tr, te in zip(*cv, strict=True):
        x, st = m.transform(core, tr)
        out[te] = m.expit(st(core[te]) @ m.logistic(x[both[tr]], trade[tr & both].astype(float), penalty=120))
    return out * sequence(p, ally)[2]


def forecasts(file):
    z, net, arms = read(file)
    with np.load(PRIOR) as f:
        for k in ("r", "u", "t"):
            np.testing.assert_array_equal(z[k], f[k])
        prior = {k: f[k] for k in f.files if k.endswith("_128")}
    return z, net, arms, prior


def main():
    z, _, arms, prior = forecasts(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    a, b, trade, who, _, _, dead = targets(z)
    label = np.where(trade, who + 1, 0)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        old = previous(z, cv, prior[split + "_128"], trade, dead)
        scores = {}
        select = scopes(z)
        for name in ("chain", "direct", "wrong", "pooled", "isolated"):
            key = split + "_" + name
            if key not in arms:
                continue
            p = arms[key].astype(float)
            r = p[:, 51:]
            q = r.sum(1)
            cond = r / q[:, None].clip(1e-12)
            scores[name] = np.c_[
                (q - trade) ** 2,
                ((np.c_[1 - q, r] - np.eye(11)[label]) ** 2).sum(1),
                ((p[:, :51] - np.eye(51)[a]) ** 2).sum(1),
                ((cond - np.eye(10)[who]) ** 2).sum(1),
                r.argmax(1) != who,
            ]
        for scope, i in select.items():
            for name in scores:
                if name == "chain":
                    continue
                g.summarize(
                    rows,
                    meta.iloc[i],
                    "brier",
                    split,
                    scope,
                    name + "_vs_chain",
                    ["trade", "named", "opener"],
                    scores[name][i, :3],
                    scores["chain"][i, :3],
                )
                j = i[trade[i]]
                g.summarize(
                    rows,
                    meta.iloc[j],
                    "given_trade",
                    split,
                    scope,
                    name + "_vs_chain",
                    ["identity", "miss"],
                    scores[name][j, 3:],
                    scores["chain"][j, 3:],
                )
            g.summarize(
                rows,
                meta.iloc[i],
                "brier",
                split,
                scope,
                "previous_vs_chain",
                ["trade"],
                ((old - trade) ** 2)[i, None],
                scores["chain"][i, :1],
            )
        print(
            split,
            ((old - trade) ** 2).mean(),
            {k: v[:, :3].mean(0).round(6).tolist() for k, v in scores.items()},
            flush=True,
        )
    pd.DataFrame(rows).to_csv(m.OUT / "roselitetrade.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
