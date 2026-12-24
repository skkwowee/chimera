"""Two-sided chain with up to two losses per side, including nontrades and ties."""

import numpy as np
from crocoiteeuclasehingeduel16 import fit
from crocoiteeuclaserelaycontrol16 import enhance
from crocoiteeuclaserelayexchange16 import designs
from crocoiteeuclaserelayweight16 import OUT, SPLITS, panel, predict
from crocoiteeuclasespurdirect16 import read, relay
from crocoiteeuclasespurdirect16 import store as spur
from scipy.special import expit


def store(k):
    return OUT / ("crocoiteeuclasewane" + k + "-local.npz")


def data():
    b, z, d, q, _, _, _, _ = panel()
    n = read("grid", relay)
    f = read("roster", relay)
    src = q[n["i"]]
    a = read("data", spur)
    count = f["live"].reshape(-1, 2, 5).sum(2)
    route = np.c_[f["static"], enhance(n, f), read("access", spur)["route"]]
    return b, d, src, n, f, a, count, route


def folds(b, src):
    for s in SPLITS:
        k = s + "_"
        yield k, b[k + "tr"][:, src], b[k + "te"][:, src].argmax(0)


# Decode each of the nine outcomes as loss counts on T, CT.
S = np.stack(np.unravel_index(np.arange(9), (3, 3)), axis=1)


def losses(f, h):
    return ((f["delay"] <= h) & f["live"]).reshape(-1, 2, 5).sum(2).clip(0, 2)


def law(x, count, obs, tr, te):
    # P(T>=1), P(T>=2|T>=1), P(CT>=1|T), P(CT>=2|CT>=1,T).
    t, c = obs.T
    p = predict(x, t > 0, tr, te, 200)

    def repeat(x, target, side):
        return fit(x, target >= 2, tr & (target > 0) & (count[:, side] > 1), 120)[te]

    w = repeat(x, t, 0)
    q = expit(w[:, 0] + (x * w[:, 1:]).sum(1)) * (count[:, 0] > 1)
    first = np.c_[1 - p, p * (1 - q), p * q]
    z = np.c_[x, t > 0, t > 1]

    def branch(w):
        offset = w[:, 0] + (x * w[:, 1:-2]).sum(1)
        return expit(offset[:, None] + w[:, -2:] @ np.array([[0.0, 1, 1], [0.0, 0, 1]]))

    u = branch(fit(z, c > 0, tr, 200)[te])
    v = branch(repeat(z, c, 1)) * (count[:, 1, None] > 1)
    prob = (first[:, :, None] * np.stack([1 - u, u * (1 - v), u * v], 2)).reshape(-1, 9)
    np.testing.assert_allclose(prob.sum(1), 1, atol=1e-6)
    return prob


def main():
    b, d, src, n, f, a, count, route = data()
    inputs = dict(designs(read("pair", relay), n, f))
    out = {}
    for h in [128, 256, 64]:
        obs = losses(f, h)
        for tag in ["access", "cue"]:
            for k, tr, te in folds(b, src):
                out[k + tag + str(h)] = law(inputs[tag], count, obs, tr, te)
            print(tag, h)
    np.savez(store("law"), **out)


if __name__ == "__main__":
    main()
