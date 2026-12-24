"""Estimate remaining reply probability at each clock without filtering on future survival."""

import numpy as np
from crocoiteeuclasebobbinpredict16 import predict
from crocoiteeuclasespooldata16 import LAGS, data, folds, read, store


def options(o, f):
    i = f["i"]
    time = o["lag"][i] / 64
    state = np.c_[f["state"], time, time * time]
    yield "state", state
    for tag in ["now", "old", "pre", "swap", "fixed", "side"]:
        yield tag, np.c_[state, f[tag + "aim"]]
    now = np.c_[state, f["nowaim"]]
    for tag in ["cues", "wrong", "damage", "risk"]:
        yield tag, np.c_[now, f[tag]]
    yield "change", np.c_[now, f["oldaim"], f["preaim"], f["fixedaim"]]


def main():
    b, *_ = data()
    o = read("data", store)
    f = read("field", store)
    i = f["i"]
    time = o["lag"][i]
    r = o["r"][i]
    out = {}
    for tag, x in options(o, f):
        for k, tr, te in folds(b, o["src"][i]):
            for name, y in [("reply", f["reply"]), ("hit", f["delay"] <= 32)]:
                out[k + tag + name] = predict(x, y, r, tr, te, r >= 0, 5)
            if tag in ["state", "now", "old"]:
                pred = np.zeros(len(r))
                for lag in LAGS:
                    ix = time == lag
                    pred[ix] = predict(
                        x[ix, :-2] if tag == "state" else x[ix], f["reply"][ix], r[ix], tr[:, ix], te[ix], ix[ix], 10
                    )
                out[k + tag + "local"] = pred
        print(tag, flush=True)
    np.savez(store("trade"), **out)


if __name__ == "__main__":
    main()
