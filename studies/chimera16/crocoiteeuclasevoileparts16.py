"""Price a possible next loss using resources and proximity to the bomb before contact."""

import numpy as np
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclasevoilefit16 import data, folds, read, spool, store
from crocoiteeuclasevoileteam16 import branch, expit, group


def main():
    b, *_ = data()
    o = read("data", spool)
    g = read("grid", store)
    z = read("race", store)
    c = read("split", store)
    ref = read("team", store)
    ix = g["ix"]
    h = g["h"]
    i = ix[h]
    x = read("field", spool)["base"][ix]
    y = o["win"][ix]
    r = o["r"][ix]
    live = o["live"][ix]
    victim = g["b"]
    alt = rotate(live)[h, victim]
    side = np.where(victim < 5, 1, -1)
    count = live.reshape(-1, 2, 5).sum(2)[h, victim // 5]
    path = o["path"][ix, -1]

    def value(v):
        share = np.exp(-path[h, v] / 500)
        hp = o["x"][i, -1, v, 0] / 100
        kit = o["kit"][i, v]
        return np.c_[share, hp, o["gear"][i, v], kit]

    vals = dict(side=side[:, None], scarce=np.c_[side, side / count])
    for tag, v in [("real", victim), ("wrong", alt)]:
        vals[tag] = np.c_[vals["scarce"], side[:, None] * value(v)]
        for j, name in enumerate(["route", "hp", "gear", "kit"]):
            vals[tag + name] = np.c_[vals["scarce"], side * value(v)[:, j]]
    out = dict(y=y)
    for k, tr, te in folds(b, o["src"][ix]):
        out[k + "direct"] = ref[k + "base"]
        for name, a in vals.items():
            event = group(g, z["y"][:, 2, None] * a).sum(1)
            logit, coef = branch(x, y, event, r, tr, te)
            base = expit(logit)
            change = expit(logit[h] + (coef[h] * a).sum(1)) - base[h]
            for tag in ["now", "split"]:
                if tag == "split":
                    l, rev = c["left"], c["right"]
                    q = z[k + "now"][:, 2].copy()
                    mass = q[l] + q[rev]
                    q[l] = mass * c[k + "now"][:, 2]
                    q[rev] = mass - q[l]
                else:
                    q = z["y"][:, 2] if tag == "oracle" else z[k + tag][:, 2]
                out[k + name + tag] = base + np.bincount(h, q * change)
        np.testing.assert_allclose(out[k + "sidenow"], ref[k + "base_side_kill_now"], atol=1e-7)
        print(k, flush=True)
    np.savez(store("parts"), **out)


if __name__ == "__main__":
    main()
