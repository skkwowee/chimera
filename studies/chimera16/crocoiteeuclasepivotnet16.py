"""Competing first opposing pairs and fold-local conditional shooter direction."""

import numpy as np
from crocoiteeuclasenorthnet16 import SPLITS, fit, panel
from crocoiteeuclaseorbitgear16 import store as orbit
from crocoiteeuclasepivotevent16 import north, store
from crocoiteeuclaseyarrownet16 import gpu, solve
from scipy.special import expit, softmax


def designs(f):
    s = ["state"]
    d = s + ["range"]
    p = d + ["path"]
    m = p + ["move"]
    lane = m + ["view", "lane"]
    for name, keys in dict(
        stock=s,
        distance=d,
        site=s + ["path"],
        path=p,
        wrong=d + ["wrong"],
        motion=m,
        lag=m + ["lag"],
        view=m + ["view"],
        lane=lane,
        action=lane + ["action"],
        swap=lane + ["swap"],
        react=lane + ["action", "react"],
        fake=lane + ["action", "fake"],
    ).items():
        yield name, np.concatenate([f[k] for k in keys], 3)


def estimate(x, mask, site, obs, keep, tr, te, weight):
    idx = np.flatnonzero(keep & (obs != -2))
    y = obs[idx, None] >= 0
    labels = y & (obs[idx, None] % 25 == np.arange(25))
    assert not labels[~mask[idx]].any()
    x = np.concatenate([np.ones((*x.shape[:3], 1), "f"), x], 3)
    train = gpu(x[idx, site[idx] - 1])
    live = gpu(mask[idx])
    target = gpu(labels)
    w = np.vstack(
        [
            solve(train, live, target, part, penalty=12).cpu().numpy()[:, :, 0]
            for part in np.array_split(tr[:, idx], (len(tr) + 5) // 6)
        ]
    )
    score = np.einsum("isjd,id->isj", x, w[te])
    score = np.where(mask[:, None], score, -np.inf)
    mass = softmax(np.concatenate([score, np.zeros((*score.shape[:2], 1))], 2), axis=2)[:, :, :25]
    pos = idx[y[:, 0]]
    state = x[pos, site[pos] - 1, obs[pos] % 25, 1:]
    v = fit(state, obs[pos] >= 25, tr[:, pos], 160)[te]
    c = expit(v[:, None, None, 0] + np.einsum("isjd,id->isj", x[:, :, :, 1:], v[:, 1:]))
    return np.concatenate([(mass * (1 - c) * weight).sum(1), (mass * c * weight).sum(1)], 1)


def main():
    b, z, d, q, base, keep, site, plant = panel()
    with (
        np.load(store("field")) as a,
        np.load(store("event")) as e,
        np.load(north("net")) as net,
        np.load(orbit("field")) as g,
    ):
        f = dict(a)
        common = g["roster"][:, :, [0, 1, 6, 7, 8, 9]] / 4
        broad = np.repeat(common[:, :, None, :], 25, axis=2)
        valid = keep & (plant <= 768)
        out = {}
        for name, x in designs(f):
            design = np.concatenate([broad, x], 3).astype("f")
            for split in SPLITS:
                k = split + "_"
                tr = b[k + "tr"][:, q]
                te = b[k + "te"][:, q].argmax(0)
                w = net[k + "guard"][:, 2]
                weight = np.c_[w, 1 - w][:, :, None]
                for label in ("hurt", "kill"):
                    p = estimate(design, f["mask"], site, e[label], valid, tr, te, weight)
                    assert np.isfinite(p).all() and (p.sum(1) <= 1 + 1e-8).all()
                    out[k + label + "_" + name] = p.astype("f")
            print(name, flush=True)
        np.savez(store("net"), **out)


if __name__ == "__main__":
    main()
