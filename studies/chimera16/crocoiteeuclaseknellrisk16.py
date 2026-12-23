"""Binary specialists for rare assistance and attacker death with identical training reads."""

import numpy as np
from crocoiteeuclasehingeduel16 import fit
from crocoiteeuclaseknellpulse16 import SPLITS, data, options, pulse, store, train
from scipy.special import expit


def specs(v):
    x = dict(options(v))
    geo = v["geo"]
    # All variables except victim and helper geometry are unchanged.
    yield "age", x["age"]
    yield "range", x["range"]
    yield "visible", x["visible"]
    yield "watch", x["watch"]
    yield "other", x["other"]
    yield "lean", x["lean"]
    yield "pulse", x["pulse"]
    yield "helper", np.c_[x["range"], geo[:, 7:9]]
    yield "duel", np.c_[x["range"], geo[:, 1:3], geo[:, 13:15]]
    yield "firing", np.c_[x["visible"], pulse(v)[0]]


def main():
    b, d, v = data()
    y = np.c_[v["label"] == 3, v["targets"][:, :2]]
    out = {}
    for name, x in specs(v):
        for split in SPLITS:
            tr, te = train(b, v, split)
            for pen in (25, 100, 350) if name in ("age", "visible", "watch", "lean") else (100,):
                p = []
                for target in y.T:
                    w = fit(x, target, tr, pen)[te.argmax(0)]
                    p.append(expit(w[:, 0] + (w[:, 1:] * x).sum(1)))
                out[split + "_" + name + str(pen)] = np.array(p).T
        print(name)
    np.savez(store("risk"), **out)


if __name__ == "__main__":
    main()
