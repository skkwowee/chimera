"""Out-of-fold races to sustained alignment and first damage from the death tick."""

import numpy as np
from crocoiteeuclasespooltrade16 import folds, predict
from crocoiteeuclasevoilefuture16 import data, read, spool, store


def designs(f):
    base = f["state"]
    yield "state", base
    yield "own", np.c_[base, f["now"][:, :2]]
    yield "rival", np.c_[base, f["now"][:, 2:]]
    for tag in ["pre", "old", "swap", "now"]:
        yield tag, np.c_[base, f[tag]]
    now = np.c_[base, f["now"]]
    for tag in ["cue", "wrong", "damage", "source"]:
        yield tag, np.c_[now, f[tag]]


def race(a, b, horizon=64):
    return np.c_[(a < b) & (a <= horizon), (b < a) & (b <= horizon)]


def main():
    b, *_ = data()
    o = read("data", spool)
    f = read("field", store)
    i = f["i"]
    r = o["r"][i]
    y = np.c_[race(f["own12"], f["rival12"]), race(f["sent"], f["taken"]), f["trade"] <= 128, f["death"] <= 128]
    out = dict(y=y, names=np.array(["aligned", "opposed", "sent", "taken", "trade", "death"]))
    print(sum(o["core"][i]), y[o["core"][i]].sum(0), flush=True)
    for tag, x in designs(f):
        for k, tr, te in folds(b, o["src"][i]):
            out[k + tag] = np.column_stack([predict(x, a, r, tr, te, r >= 0, 10) for a in y.T])
        print(tag, flush=True)
    np.savez(store("fit"), **out)


if __name__ == "__main__":
    main()
