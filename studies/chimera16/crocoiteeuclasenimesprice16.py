"""Value loss of an individual player relative to other survivors on that team."""

import numpy as np
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclaselyonlink16 import bank, folds
from crocoiteeuclaselyonprice16 import fields, fit
from crocoiteeuclasenimesfit16 import data, pop, read, store, weave
from crocoiteeuclasenimeslink16 import options
from scipy.special import expit


def relative(a, f):
    h, j = f["h"], f["j"]
    group = 2 * h + j // 5
    live = np.zeros((len(a["r"]), 10), bool)
    live[h, j] = True
    lookup = np.full(live.shape, -1)
    lookup[h, j] = np.arange(len(j))
    alt = lookup[h, rotate(live)[h, j]]
    assert (alt >= 0).all()
    x = np.c_[f["space"][:, 4:8], a["kit"][h, j], f["assist"][:, :2]]
    center = np.stack([np.bincount(group, m)[group] / np.bincount(group)[group] for m in x.T], 1)
    return x - center, alt


def levels(a, f, w, te, mode):
    i = a["i"]
    x = a["rich"]
    sign = np.where(a["v"] < 5, 1.0, -1.0)
    good = (a["actor"][i] == a["u"]) & (a["victim"][i] == a["v"])
    ev = np.where(a["yes"], np.where(a["victim"] < 5, 1.0, -1.0), 0.0)
    marks = fields(x, ev, a["dt"] <= 32, a["reply"] <= 128, "context")
    item, alt = relative(a, f)
    if mode == "rotate":
        item = item[alt]
    if mode == "team":
        item = item[:, :0]
    victim = sign[:, None] * item[f["receiver"]]
    actor = -sign[:, None] * item[f["sender"]]
    observed = np.zeros((len(x), 2 * item.shape[1]))
    observed[i[good]] = np.c_[victim[good], actor[good] * (a["reply"][i[good]] <= 128)[:, None]]
    coef = fit(np.c_[x, marks, observed], a["win"], w, 3)[te, 1 + x.shape[1] :]
    common = coef[:, : marks.shape[1]]
    spec = coef[:, marks.shape[1] :]
    loss = (spec[i, : item.shape[1]] * victim).sum(1)
    answer = (spec[i, item.shape[1] :] * actor).sum(1)
    out = []
    for fast in [True, False]:
        for reply in [False, True]:
            baseline = np.zeros(len(i))
            for direction in [1.0, -1.0]:
                feat = fields(x, np.full(len(x), direction), np.full(len(x), fast), np.full(len(x), reply), "context")
                baseline += (feat * common).sum(1)[i] * (sign == direction)
            out.append(baseline + loss + int(reply) * answer)
    return np.array(out)


def main():
    b, d, src, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    pack = bank()
    z = read("seed", store)
    inc = read("value", pop)
    i = a["i"]
    n = len(src)
    r = a["r"]
    out = dict(y=a["win"][:n])

    def pool(x):
        return np.bincount(i, x)[:n]

    for k, tr, te in folds(b, a["src"]):
        w = tr / np.bincount(r)[r]
        w *= 500 / w.sum(1, keepdims=True)
        warp = inc[k + "warp"]
        stream = list(options(a, k, pack, z))
        _, first, later, rate = stream[0]
        null = 1 - pool(first + later)
        for mode in ["team", "role", "rotate"]:
            offset = levels(a, f, w, te, mode)
            keep = i < n
            j = i[keep]

            def value(intercept, offset=offset, j=j, keep=keep, rate=rate):
                v = expit(intercept[j] + offset[:, keep])
                return v[::2] * (1 - rate[keep]) + v[1::2] * rate[keep]

            low = np.full(n, -60.0)
            high = -low
            for _ in range(34):
                mid = (low + high) / 2
                u, v = value(mid)
                up = null * expit(mid) + np.bincount(j, first[keep] * u + later[keep] * v) < warp
                low = np.where(up, mid, low)
                high = np.where(up, high, mid)
            mid = (low + high) / 2
            u, v = value(mid)
            for tag, q, p, _ in stream:
                pred = null * expit(mid) + np.bincount(j, q[keep] * u + p[keep] * v)
                if tag == "tartan":
                    np.testing.assert_allclose(pred, warp, atol=1e-7, rtol=0)
                out[k + mode + tag] = pred
            print(k, mode, flush=True)
    np.savez(store("price"), **out)


if __name__ == "__main__":
    main()
