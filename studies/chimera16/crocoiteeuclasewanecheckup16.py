"""Matched training support, count-only and identity-preserving casualty controls."""

import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasewanelaw16 import OUT, data, folds, read, relay, store


def scopes(count, n):
    return dict(
        all=count[:, 0] > 0,
        equal=count[:, 0] == count[:, 1],
        multi=count.min(1) > 1,
        lone=count.min(1) == 1,
        late=n["age"] >= 25 * 64,
    )


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    rows = []

    risk = read("risk", store)
    law = read("law", store)
    price = read("price", store)
    matched = read("matched", store)
    integral = read("integral", store)
    e = read("exchange", relay)
    ctrl = read("control", relay)
    y = b["win"][src]
    for k, _, _ in folds(b, src):
        base = matched[k + "route"]
        prior = base + ((e[k + "cue"][:, 1:] - e[k + "access"][:, 1:]) * ctrl[k + "price"]).sum(1)
        v = price[k + "slack128"]
        countdelta = ((law[k + "cue128"] - law[k + "access128"]) * v).sum(1)
        slotdelta = ((risk[k + "historylaw"] - risk[k + "movelaw"]) * v).sum(1)
        p = {tag: matched[k + tag] for tag in ["route", "rich", "slot", "shrink", "balanced"]}
        p.update(
            prior=prior,
            combined=base + countdelta + slotdelta,
            scale=base + 2 * slotdelta,
            weighted=p["balanced"] + countdelta + slotdelta,
        )
        for name in ["core", "toward", "still", "wrong"]:
            z = k + name
            p[name] = base + countdelta + integral[z + "history"] - integral[z + "move"]
            p[name + "mix"] = integral[z + "history"]
        u = k + "toward"
        for tag in ["lag", "wound", "fake", "view"]:
            p[tag] = base + countdelta + integral[u + tag] - integral[u + "move"]
        p["rotate"] = base + countdelta + integral[u + "rotatehistory"] - integral[u + "rotatemove"]
        vals = {tag: ((prob.clip(0, 1) - y) ** 2)[:, None] for tag, prob in p.items()}
        tests = (
            [("combined", tag) for tag in ["route", "prior", "slot", "rich", "shrink", "weighted", "scale"]]
            + [
                ("toward", tag)
                for tag in [
                    "combined",
                    "core",
                    "prior",
                    "still",
                    "wrong",
                    "rotate",
                    "lag",
                    "wound",
                    "fake",
                    "view",
                    "towardmix",
                ]
            ]
            + [("towardmix", "coremix"), ("towardmix", "prior"), ("weighted", "balanced")]
        )
        mask = scopes(count, n)
        mask.update(first=n["age"] == 32, competitive=(base >= 0.2) & (base <= 0.8), untied=a["state"] < 5)
        for scope, m in mask.items():
            compare(rows, d, r, m, 0, scope, k[:-1], vals, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasewanecheckup.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
