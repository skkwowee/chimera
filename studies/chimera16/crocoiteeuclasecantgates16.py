"""At a fixed precontact read, does predicting a stop before firing improve directed damage?"""

import numpy as np
from crocoiteeuclasecantmodel16 import data, designs, extra, flint, folds, options, predict, read, speeds, store, vane
from crocoiteeuclasecleatcount16 import fit
from scipy.special import expit


def main():
    b, d, src, n, f, a, count, route = data()
    history = read("history", store)
    x = history["x"]
    s = read("pose", flint)
    i, j, h = s["i"], s["j"], s["h"]
    p = read("probe", flint)
    e = read("events", flint)
    idx = read("model", flint)["idx"]
    q = read("line", vane)
    base = options(n, f, read("leave", vane), a, count)["current"][q["ix"]]
    both = dict(designs(p, idx, base))["both"]
    kin = extra(x)
    cur = np.linalg.norm(speeds(x)["four"][i, j], axis=1)
    active = cur > 100
    # For shots in ticks 1-4 the preceding displacement includes observed history.
    dt = e["fire"]
    row = np.arange(len(i))
    end = dt.clip(1, 32) - 1
    endpos = s["pose"][row, end, 0, 2:4]
    start = s["pose"][row, (end - 4).clip(0), 0, 2:4]
    t = np.where(end < 4)[0]
    slot = np.searchsorted(-history["slots"], end[t] - 4)
    start[t] = x[i[t], slot, j[t], 2:4]
    slow = np.linalg.norm(endpos - start, axis=1) * 16 < 45
    fire = dt <= 32
    y = e["hit"] <= 128
    out = dict(active=active, stop=fire & slow, fire=fire, hit=y)
    for tag, u in [("both", both), ("kin", np.c_[both, kin[i, j], kin[i, h]])]:
        for k, tr, te in folds(b, src):
            m = tr[:, i]
            fold = te[i]
            z = k + tag
            prob = predict(u, fire, m, fold, 180)
            conditional = predict(u, slow, m & fire, fold, 180)
            out[z + "fire"] = prob
            out[z + "stop"] = prob * conditional
            out[z + "direct"] = predict(u, y, m, fold, 180)
            w = fit(np.c_[u, fire, fire & slow], y, m, 180)[fold]
            off = w[:, 0] + (w[:, 1:-2] * u).sum(1)
            val = expit(off[:, None] + w[:, -2:] @ np.array([[0, 1, 1], [0, 0, 1]]))
            out[z + "mix"] = (np.c_[1 - prob, prob * (1 - conditional), prob * conditional] * val).sum(1)
        print(tag)
    print(active.sum(), (active & fire).sum(), (active & fire & slow).sum())
    np.savez(store("gates"), **out)


if __name__ == "__main__":
    main()
