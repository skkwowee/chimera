"""Match the training rounds, counts and surviving players at kills and scheduled reads."""

import numpy as np
from crocoiteeuclasewarpsample16 import data, folds, inputs, learn, read, store


def main():
    b, d, src, n, f, a, count, route = data()
    at, g, h = inputs(n, a, f)
    q = read("match", store)
    i = at["i"]
    y = b["win"][src]
    r = n["r"]
    out = {}
    for tag in ["core", "aim", "wrong"]:
        for name, mask in [("matched", q["ok"]), ("positive", q["ok"] & (q["lag"] > 0)), ("all", i >= 0)]:
            if tag != "core" and name == "positive":
                continue
            pairs = dict(kill=h[tag][mask], prior=g[tag][q["nearest"][mask]])
            if name != "all":
                pairs["post"] = g[tag][q["j"][mask]]
                pairs["origin"] = g[tag][i[mask]]
            for label, x in pairs.items():
                for k, tr, te in folds(b, src):
                    out[k + tag + name + label] = learn(x, y[i[mask]], r[i[mask]], tr[:, i[mask]], te[i], h[tag])
            print(name, tag, mask.sum())
    np.savez(store("phase"), **out)


if __name__ == "__main__":
    main()
