"""Price opposite duel outcomes separately by lead time. Keep Calico return probabilities frozen."""

import numpy as np
from crocoiteeuclasehingeduel16 import expit, fit
from crocoiteeuclasesateenjudge16 import choices, pairs, replace
from crocoiteeuclasesateenstage16 import calico, data, folds, pop, read, store, weave


def alternatives(stage, z, e, rev, k):
    for window in ["early", "late"]:
        p = stage[k + "motion" + window]
        yield window, "motion", p
        for tag, q in choices(k, z, stage, e, rev, window):
            if tag in ["base", "aim", "history", "support", "fresh", "mix"]:
                yield window, tag, replace(p, e, rev, q)
        for tag in ["focus", "cue", "swap"]:
            yield window, tag, stage[k + tag + window]


def load():
    stage = read("stage", store)
    for tag in ["focus", "cue", "swap"]:
        stage.update(read(tag, store))
    return stage


def main():
    b, d, src, *_ = data()
    a = read("data", weave)
    z = read("duel", store)
    stage = load()
    e, rev, _, _ = pairs(a)
    anchor = read("value", pop)
    helper = read("help", calico)
    i = a["i"]
    sign = np.where(a["v"] < 5, 1, -1)
    event = np.where(a["yes"], np.where(a["victim"] < 5, 1.0, -1.0), 0)
    early = a["dt"] <= 32
    trade = a["reply"] <= 128
    r = a["r"]
    x = a["rich"]
    direct = read("direct", calico)
    out = dict(y=a["win"][: len(src)])
    for k, tr, te in folds(b, a["src"]):
        w = tr / np.bincount(r)[r]
        w *= 500 / w.sum(1, keepdims=True)
        rate = np.bincount(helper["edge"], helper[k + "motion"], minlength=len(i))
        out[k + "warp"] = anchor[k + "warp"]
        for name, design in [
            ("plain", event[:, None]),
            ("clock", np.c_[event, event * early]),
            ("trade", np.c_[event, event * early, event * trade]),
        ]:
            coef = fit(np.c_[x, design], a["win"], w, 3)[te]
            base = coef[:, 0] + (x * coef[:, 1 : x.shape[1] + 1]).sum(1)
            cost = coef[:, 1 + x.shape[1] :]
            values = {}
            for window, tag, q in alternatives(stage, z, e, rev, k):
                delta = cost[:, 0].copy()
                if name != "plain" and window == "early":
                    delta += cost[:, 1]
                logit = base[i] + sign * delta[i]
                price = expit(logit)
                if name == "trade":
                    price += rate * (expit(logit + sign * cost[i, 2]) - price)
                values[tag] = values.get(tag, 0) + np.bincount(i, q * (price - expit(base[i])))
            if name == "plain":
                for key in ["motion", "now"]:
                    values["direct" + key] = np.bincount(i, direct[k + key] * (price - expit(base[i])))
                static = values["directnow"]
                out[k + "direct"] = (anchor[k + "warp"] + (values["directmotion"] - static)[: len(src)]).clip(0, 1)
            for tag, val in values.items():
                out[k + name + tag] = (
                    anchor[k + "warp"] + (expit(base) + val)[: len(src)] - anchor[k + "deathsidenow"]
                ).clip(0, 1)
                out[k + name + "matched" + tag] = (anchor[k + "warp"] + (val - values["motion"])[: len(src)]).clip(0, 1)
        print(k, flush=True)
    np.savez(store("price"), **out)


if __name__ == "__main__":
    main()
