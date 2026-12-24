"""Compare integrated and realized directional marks against direct targets."""

import numpy as np
from crocoiteeuclasehingeduel16 import expit, fit
from crocoiteeuclasevoilefit16 import data, designs, folds, predict, read, spool, store


def prices(x, event, a, r, tr, te, sign):
    w = tr / np.bincount(r)[r]
    w *= 500 / w.sum(1, keepdims=True)
    coef = fit(np.c_[x, event * sign[:, None]], a, w, 10)[te]
    logit = coef[:, 0] + (coef[:, 1:-2] * x).sum(1)
    base = expit(logit)
    return base, expit(logit[:, None] + coef[:, -2:] * sign[:, None]) - base[:, None]


def mix(base, diffs, q):
    return base + (diffs * q / q.sum(1, keepdims=True).clip(min=1)).sum(1)


def main():
    b, *_ = data()
    o = read("data", spool)
    f = read("field", store)
    z = read("fit", store)
    i = f["i"]
    r = o["r"][i]
    team = read("field", spool)["now"][i]
    y = np.c_[z["y"][:, 4:], o["win"][i]]
    out = dict(y=y, names=np.array(["trade", "death", "round"]))
    now = dict(designs(f))["now"]
    for k, tr, te in folds(b, o["src"][i]):
        bank = {}
        for h, a in enumerate(y.T):
            x = team if h == 2 else now
            sign = np.where(f["j"] >= 5, 1, -1) if h == 2 else np.ones(len(r))
            bank.setdefault("direct", []).append(predict(x, a, r, tr, te, r >= 0, 10))
            for tag, start in [("aim", 0), ("hit", 2)]:
                event = z["y"][:, start : start + 2]
                base, delta = prices(x, event, a, r, tr, te, sign)
                for name in ["oracle", "state", "own", "old", "swap", "now", "cue"]:
                    q = event if name == "oracle" else z[k + name][:, start : start + 2]
                    bank.setdefault(tag + name, []).append(mix(base, delta, q))
        out.update({k + name: np.column_stack(p) for name, p in bank.items()})
        print(k, flush=True)
    np.savez(store("chain"), **out)


if __name__ == "__main__":
    main()
