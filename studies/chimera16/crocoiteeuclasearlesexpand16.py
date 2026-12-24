"""Match the duel network training pool for direct casualty predictions."""

import numpy as np
from crocoiteeuclasearlesdirect16 import data, fields, folds, law, losses, path, pop, read, weave
from crocoiteeuclasesergegrid16 import heddle


def main():
    b, d, src, n, f = data()
    a = read("data", weave)
    g = read("grid", heddle)
    obs = losses(g, 128)
    np.testing.assert_array_equal(obs[: len(src)], losses(f, 128))
    count = g["live"].reshape(-1, 2, 5).sum(2)
    out = {}
    for tag, x in fields(a, read("field", pop)):
        if tag not in ["corner", "motion", "view"]:
            continue
        for k, tr, te in folds(b, a["src"]):
            out[k + "expanded" + tag] = law(x, count, obs, tr, te)[: len(src)]
        print(tag, flush=True)
    np.savez(path("expand"), **out)


if __name__ == "__main__":
    main()
