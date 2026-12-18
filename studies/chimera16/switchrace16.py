"""Who damages whom first in the 32 ticks after rifle impact? All windows end before forecast."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from retaliatescore16 import evaluate
from routeeconomy16 import features


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    c = np.load(OUT / "retaliate-local.npz")
    e = c["event"]
    race = c["race"]
    r, j = np.where((e[..., 0] > 0) & (e[..., 5] == 0) & race[..., 0].any(2))
    age, i, _, left, _, _ = e[r, j].T
    x = np.load(OUT / "finepose-local.npy", mmap_mode="r")[r, 15 - age // 8]
    a = np.arange(len(r))
    s = np.arange(10)
    ally = (s // 5 == j[:, None] // 5) & (s != j[:, None]) & (x[..., 5] > 0)
    dist = np.linalg.norm(x[..., :3] - x[a, j, None, :3], axis=2)
    order = np.argsort(np.where(ally, dist, np.inf), axis=1)
    k = order[:, 0]
    valid = ally.any(1) & (x[a, i, 5] > 0) & (x[a, j, 5] > 0)
    # Exclude impact-tick exchanges with this helper.
    ans = c["answer"]
    valid &= (race[r, j, k, 3] == 0) & (ans[r, j, k, 7] == 0)
    m = ally.sum(1) > 1
    alt = np.where(m, order[:, 1], k)
    r, j, k, i, x, age, left, m, alt = (v[valid] for v in (r, j, k, i, x, age, left, m, alt))
    a = np.arange(len(r))
    assert (k != j).all() and (k // 5 == j // 5).all()
    u = x[a, i, :3]
    v = x[a, j, :3] - u
    b = x[a, k, :3] - u

    def norm(q):
        return np.linalg.norm(q, axis=1)

    def angle(p):
        z = x[a, p, :3] - u
        return np.rad2deg(np.arccos(np.clip((v * z).sum(1) / np.maximum(1, norm(v) * norm(z)), -1, 1)))

    def aim(q, p):
        return abs((np.degrees(np.arctan2(q[:, 1], q[:, 0])) - x[a, p, 3] + 180) % 360 - 180)

    theta = angle(k)
    vision = np.load(OUT / "pastview-local.npz")["possible"]
    t = 7 - age // 32
    seen = vision[r, t, k, i]
    exposed = vision[r, t, i, k]
    out = ans[r, j, k, 1]
    incoming = race[r, j, k, 1]
    chain = race[r, j, k, 4] > 0
    helper = (out > 0) & ((incoming == 0) | (out < incoming))
    attacker = (incoming > 0) & ((out == 0) | (incoming < out))
    tie = (out == incoming) & (out > 0)
    near = norm(v - b) <= 500
    # Match within each development group without inspecting responses.
    rnd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    prior = ans[r, j, k, 3] > 0
    key = np.column_stack([seen, exposed, prior, left == 0])
    xmatch = np.column_stack([norm(v) / 250, norm(b) / 250, aim(-b, k) / 25, aim(b, i) / 20, norm(v - b) / 175])
    matched = np.zeros(len(r), bool)
    for group in [r < n, r >= n]:
        l = np.flatnonzero(group & near & (theta <= 10))
        w = np.flatnonzero(group & near & (theta > 10))
        delta = np.abs(xmatch[l, None] - xmatch[w])
        ok = (key[l, None] == key[w]).all(2) & (delta.max(2) <= 1) & (rnd[l, None] != rnd[w])
        lefts, rights = np.where(ok)
        used = set()
        for idx in np.argsort(delta[ok].sum(1)):
            aa, bb = l[lefts[idx]], w[rights[idx]]
            if rnd[aa] in used or rnd[bb] in used:
                continue
            used.update([rnd[aa], rnd[bb]])
            matched[[aa, bb]] = True
    rows = []
    for g, group in [("scored", r < n), ("extra", r >= n)]:
        for context, mask in dict(
            all=r >= 0, lethal=left == 0, near=near, matched=matched, mutual=near & seen & exposed
        ).items():
            for label, band in dict(all=r >= 0, narrow=theta <= 10, wide=theta > 10).items():
                z = group & mask & band
                rows.append(
                    dict(
                        group=g,
                        context=context,
                        band=label,
                        cases=z.sum(),
                        helper=(helper & z).sum(),
                        shooter=(attacker & z).sum(),
                        rapid_shooter=(attacker & chain & z).sum(),
                        tie=(tie & z).sum(),
                        neither=(z & (out == 0) & (incoming == 0)).sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "switchrace.csv", index=False)

    def pack(*items):
        z = np.zeros((len(d), len(items)))
        np.add.at(z, r, np.column_stack(items) * np.where(j < 5, 1.0, -1.0)[:, None])
        return z

    state, pre = features(d, h)
    base = np.c_[
        state["clock_linear"],
        pack(
            np.ones(len(r)),
            age / 96,
            left == 0,
            norm(v) / 1000,
            norm(b) / 1000,
            seen,
            exposed,
            aim(-b, k) / 180,
            aim(b, i) / 180,
            ans[r, j, k, 3] > 0,
            ans[r, j, k, 4] > 0,
            race[r, j, k, 2] > 0,
            m,
        ),
    ]
    common = np.c_[base, pack(near, norm(v - b) / 1000)]

    def spread(p):
        z = angle(p)
        return pack(m & (z <= 10), m * np.exp(-z / 15))

    models = dict(
        base=base,
        common=common,
        angle=np.c_[common, spread(k)],
        alternate=np.c_[common, spread(alt)],
        race=np.c_[common, pack(helper, attacker)],
        rapid=np.c_[common, pack(attacker & chain)],
        both=np.c_[common, pack(out > 0, incoming > 0)],
    )
    evaluate(d, models, pre, np.bincount(r, minlength=len(d)) > 0, "switchscore.csv")


if __name__ == "__main__":
    main()
