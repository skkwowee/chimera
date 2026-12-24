"""Score all 934 held-out events, never conditioning test eligibility on a future trade."""

import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read
from crocoiteeuclasewarpsample16 import keel


def store(k):
    return OUT / ("crocoiteeuclasewarp" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    at = read("access", keel)
    q = read("phase", store)
    y = b["win"][src[at["i"]]]
    for k, _, _ in folds(b, src):
        err = {name[len(k) :]: ((prob - y) ** 2)[:, None] for name, prob in q.items() if name.startswith(k)}
        tests = []
        for tag in ["core", "aim", "wrong"]:
            tests.append((tag + "allprior", tag + "allkill"))
            for period in ["matched", "positive"] if tag == "core" else ["matched"]:
                tests.extend([(tag + period + s, tag + period + "kill") for s in ["post", "prior", "origin"]])
        for suffix in ["matchedkill", "matchedpost", "matchedprior", "allkill", "allprior"]:
            tests.extend([("aim" + suffix, tag + suffix) for tag in ("wrong", "core")])
        for scope, mask in dict(all=y >= 0, no_attempt=~at["prior"], late=at["age"] >= 26 * 64).items():
            compare(rows, d, at["r"], mask, 0, scope, k[:-1], err, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasewarpsupport.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
