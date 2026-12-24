"""Value marginal deaths, directed pairs and trades in each outer training fold."""

import numpy as np
from crocoiteeuclasecalicoscore16 import add, data, dimity, folds, links, pop, read, store, weave
from crocoiteeuclasehingeduel16 import expit, fit


def main():
    b, d, src, *_ = data()
    a = read("data", weave)
    f = read("field", pop)
    who = read("fit", store)
    helping = read("help", store)
    prior = read("victim", dimity)
    anchor = read("value", pop)
    r = a["r"]
    x = a["rich"]
    i, u, v = a["i"], a["u"], a["v"]
    edge = helping["edge"]
    sign = np.where(v < 5, 1, -1)
    yes = (a["actor"][i] == u) & (a["victim"][i] == v) & a["yes"][i]
    seen = f["clear"] * f["focus"]

    def resources(j, s):
        return np.c_[a["gear"][i, j], a["kit"][i, j], a["x"][i, -1, j, 0] / 100, f["space"][s, 7]]

    vr = resources(v, f["receiver"])
    ar = resources(u, f["sender"])
    threat = np.c_[seen, f["near"], f["space"][f["sender"], 1], f["space"][f["receiver"], 1]]
    out = {"y": a["win"][: len(src)]}
    for k, tr, te in folds(b, a["src"]):
        weights = tr / np.bincount(r)[r]
        weights *= 500 / weights.sum(1, keepdims=True)

        def save(tag, p, k=k):
            out[k + tag] = (anchor[k + "warp"] + p[: len(src)] - anchor[k + "deathsidenow"]).clip(0, 1)

        out[k + "warp"] = anchor[k + "warp"]
        pairs = {}
        for tag, _, pair, triple in links(a, f, k, who, helping, prior[k + "joint"]):
            if tag in ["motion", "now", "cue", "lag", "assistswap", "killerwrong", "flat"]:
                pairs[tag] = (pair, add(edge, triple, len(i)))
        cases = [
            ("joint", sign[:, None], False),
            ("victim", sign[:, None] * np.c_[np.ones(len(i)), vr], False),
            ("pair", sign[:, None] * np.c_[np.ones(len(i)), vr, ar], False),
            ("aim", sign[:, None] * np.c_[np.ones(len(i)), vr, ar, threat], False),
            ("trade", sign[:, None], True),
            ("resources", sign[:, None] * np.c_[np.ones(len(i)), vr, ar], True),
        ]
        for name, design, branch in cases:
            mark = np.stack([np.bincount(i, col * yes) for col in design.T], axis=1)
            if branch:
                mark = np.c_[mark, mark[:, 0] * (a["reply"] <= 128)]
            coef = fit(np.c_[x, mark], a["win"], weights, 3)[te]
            base = coef[:, 0] + (x * coef[:, 1 : 1 + x.shape[1]]).sum(1)
            cost = coef[:, 1 + x.shape[1] :]
            logit = base[i] + (cost[i, : design.shape[1]] * design).sum(1)
            plain = expit(logit)
            gain = expit(logit + sign * cost[i, -1]) - plain if branch else np.zeros(len(i))
            for tag, (p, t) in pairs.items():
                if name in ["joint", "victim"] and tag != "motion":
                    continue
                save(name + "_" + tag, expit(base) + np.bincount(i, p * (plain - expit(base[i])) + t * gain))
        print(k, flush=True)
    np.savez(store("price"), **out)


if __name__ == "__main__":
    main()
