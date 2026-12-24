"""Count-weighted tactical branches versus direct and zero-replacement controls."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds, wane
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read, store


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    rows = []

    s = read("leave", store)
    ch = read("chain", store)
    g = read("guard", store)
    val = read("value", store)
    i = s["i"]
    y = b["win"][src]
    risk = read("risk", wane)
    law = read("law", wane)
    price = read("price", wane)
    from crocoiteeuclasecleatcount16 import store as cleat

    shrink = read("shrink", cleat)
    for k, _, _ in folds(b, src):
        err = {}
        for tag in ["team", "full"]:
            for mode in ["mix", "direct", "only"]:
                err[tag + mode] = np.column_stack(
                    [(ch[k + tag + t + mode] - ch[t]) ** 2 for t in ["support", "hurt", "danger"]]
                )
        for scope, m in dict(all=i >= 0, visible=s["visible"], cue=s["cue"].any(1), solo=~s["prior"]).items():
            compare(
                rows,
                d,
                r[i],
                m,
                0,
                scope,
                k[:-1],
                err,
                [
                    ("fullmix", "fulldirect"),
                    ("fullmix", "fullonly"),
                    ("fullmix", "teammix"),
                    ("fulldirect", "teamdirect"),
                ],
                ["support", "hurt", "danger"],
            )
            z = ch[k + "fulllaw"]
            events = dict(gap=s["gap"], fresh=s["fresh"])
            sub = {
                tag: np.column_stack([(g[k + tag + t] - events[t]) ** 2 for t in events]) for tag in ["full", "team"]
            }
            sub["chain"] = (z[:, [0, 2]] - np.c_[s["gap"], s["fresh"]]) ** 2
            compare(rows, d, r[i], m, 0, scope, k[:-1], sub, [("chain", "full"), ("chain", "team")], ["gap", "fresh"])
        delta = (
            (law[k + "cue128"] - law[k + "access128"] + risk[k + "historylaw"] - risk[k + "movelaw"])
            * price[k + "slack128"]
        ).sum(1)
        base = shrink[k + "3"] + delta
        probs = dict(base=base, direct=val[k + "direct"] + delta, context=val[k + "context"] + delta)
        for name in ["law", "fire", "joint"]:
            for mode in ["mix", "direct"]:
                probs[name + mode] = base + val[k + "full" + name + mode] - val[k + "team" + name + mode]
        tests = [(name, "base") for name in probs if name != "base"] + [("jointmix", "jointdirect")]
        err = {name: ((p.clip(0, 1) - y) ** 2)[:, None] for name, p in probs.items()}
        for scope, m in dict(
            all=r >= 0, equal=count[:, 0] == count[:, 1], eligible=np.bincount(i, minlength=len(r)) > 0
        ).items():
            compare(rows, d, r, m, 0, scope, k[:-1], err, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasevanescores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
