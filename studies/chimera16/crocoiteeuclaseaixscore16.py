"""Round-balanced Brier and log loss across off-angle opportunities, including no observed turn."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixfit16 import data, folds, read, store, weave
from crocoiteeuclaseoxfordpool16 import pop, sat
from crocoiteeuclasesateentime16 import OUT, compare


def tests():
    return [
        ("vision", "base"),
        ("move", "vision"),
        ("move", "peer"),
        ("context", "move"),
        ("gun", "context"),
        ("step", "context"),
        ("both", "context"),
        ("both", "wrong"),
        ("both", "gun"),
        ("both", "step"),
        ("split", "both"),
    ]


def groups(a, l, src):
    z = read("field", sat)
    f = read("field", pop)
    i, u, v = a["i"], a["u"], a["v"]
    hidden = ~z["wall"].any(1)
    gun, step = a["cues"][i, :, v].any(1).T
    multi = z["other"] != np.arange(len(i))
    clear = f["clear"] & (a["flash0"][i, u] < 0.2)
    off = (i < len(src)) & l["eligible"]
    return dict(
        all=off,
        clear=off & clear,
        hidden=off & hidden,
        gun=off & hidden & gun,
        step=off & hidden & step & ~gun,
        quiet=off & hidden & ~step & ~gun,
        multi=off & hidden & multi,
        smoke=off & a["smoke0"][i, u, v],
        flash=off & (a["flash0"][i, u] > 0.2),
        survive=off & l["alive"][i, u],
    )


def main():
    b, d, src, n, f = data()
    a = read("data", weave)
    l = read("label", store)
    g = groups(a, l, src)
    r = a["r"][a["i"]][l["eligible"]]
    rows = []
    for key, end in [("fit", 28), ("long", 60)]:
        z = read(key, store)
        y = l["delay"][l["eligible"]] <= end
        for k, _, _ in folds(b, src):
            vals = {}
            for label, p in z.items():
                if not label.startswith(k):
                    continue
                p = p.astype(float).clip(1e-8, 1 - 1e-8)
                vals[label[len(k) :]] = np.c_[(p - y) ** 2, -np.where(y, np.log(p), np.log1p(-p))]
            for tag, take in g.items():
                mask = take[l["eligible"]]
                if k == "strict_":
                    print(key, tag, mask.sum(), y[mask].sum(), flush=True)
                compare(rows, d, r, mask, 0, key + tag, k[:-1], vals, tests(), ["brier", "log"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
