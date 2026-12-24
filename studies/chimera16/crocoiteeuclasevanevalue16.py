"""Round-level value of predicted actor exits and teammate fire. Compare matched direct models."""

import numpy as np
from crocoiteeuclasecleatcount16 import balance, fit, folds, predict
from crocoiteeuclasevanesector16 import data, read, relay, store
from scipy.special import expit


def main():
    b, d, src, n, f, a, count, route = data()
    s = read("leave", store)
    chain = read("chain", store)
    i, j = s["i"], s["j"]
    y = b["win"][src]

    def team(v):
        return np.bincount(i * 2 + j // 5, weights=v, minlength=len(y) * 2).reshape(-1, 2)

    def pool(z):
        return np.hstack([team(v) for v in z.T])

    ctx = np.c_[route, team(i >= 0), team(s["prior"]), team(s["visible"]), team(s["cue"].any(1))]
    law = np.c_[s["gap"], s["held"] & ~s["fresh"], s["fresh"]]
    combat = np.c_[chain["support"], chain["hurt"], chain["danger"]]
    r = read("ray", relay)
    early = read("guard", store)
    direct = np.c_[
        ctx,
        team(np.exp(-r["angle0"][i, j, s["h"]] / 10)),
        team(np.exp(-r["angle0"][i, s["h"], j] / 10)),
        team(n["cue"].any(1)[i, j, 0]),
    ]
    out = {}
    for k, tr, te in folds(b, src):
        wt = balance(tr, n["r"])
        out[k + "direct"] = predict(direct, y, wt, te, 3)
        out[k + "context"] = predict(ctx, y, wt, te, 3)
        for name, obs in [("law", law), ("fire", combat), ("joint", np.c_[law, combat])]:
            z = pool(obs)
            w = fit(np.c_[ctx, z], y, wt, 100)[te]
            width = ctx.shape[1] + 1
            off = w[:, 0] + (ctx * w[:, 1:width]).sum(1)
            for model in ("team", "full"):
                tag = k + model
                for mode in ["direct", "mix"]:
                    act = chain[tag + "law"]
                    if mode == "direct":
                        gap = early[tag + "gap"]
                        fresh = early[tag + "fresh"]
                        act = np.c_[gap, (early[tag + "depart"] - gap - fresh).clip(0), fresh]
                    fight = np.column_stack([chain[tag + t + mode] for t in ("support", "hurt", "danger")])
                    expected = pool({"law": act, "fire": fight, "joint": np.c_[act, fight]}[name])
                    out[tag + name + mode] = expit(off + (expected * w[:, width:]).sum(1))
        print(k)
    np.savez(store("value"), **out)


if __name__ == "__main__":
    main()
