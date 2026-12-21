"""Do two slow teammates depart in the next two seconds?

Compare independent held probabilities with conditioning on one teammate
departing, symmetrized over both orders. Conditioning selects *training*
rows only. At scoring multiply by the initiating marginal in each
direction and average. The two starts can occur in either order.

Age and cyclic-teammate tests preserve the correct individual forecast
and geometry, changing which view angles create a link. Group observations
are unordered pairs, so a team with four candidates contributes six.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from commitwave16 import binary, data
from exactbridge16 import partners
from history16 import OUT, development, load_forecasts
from startfocus16 import inputs, read
from startgrid16 import pair


def geometry(h, g, i, j, k):
    x = h[g["r"][i], -1]
    delta = x[np.arange(len(i)), k, :3] - x[np.arange(len(i)), j, :3]
    dist = np.linalg.norm(delta, axis=1)
    phi = np.arctan2(delta[:, 1], delta[:, 0])
    near = np.exp(-dist / 650)
    height = abs(delta[:, 2]) / 200

    def link(yaw):
        a, b = np.deg2rad(yaw[np.arange(len(i)), j]), np.deg2rad(yaw[np.arange(len(i)), k])
        face = np.cos(a - b)
        left, right = np.cos(a - phi), -np.cos(b - phi)
        return np.c_[
            face,
            near * face,
            near * (left + right),
            near * np.maximum(left, right),
            near * np.minimum(left, right),
            near * (face > 0.7),
            near * (face < -0.7),
        ]

    now = x[:, :, 3]
    peer = now[np.arange(len(i))[:, None], g["peer"][i]]
    old = h[g["r"][i], -3, :, 3]
    block = np.c_[near, (dist < 350), (dist < 1000), height.clip(0, 2)]
    return dist, block, dict(view=link(now), peer=link(peer), lag=link(old))


def study(d, h, n, g, t, z, side):
    r = t["r"]
    u, v, forms = inputs(g, h, z["slow"], side)
    idx = np.full(z["slow"].shape, -1, int)
    idx[u, v] = np.arange(len(u))
    with np.load(OUT / f"startfocus-{side}-local.npz") as f:
        np.testing.assert_array_equal(f["i"], u)
        np.testing.assert_array_equal(f["j"], v)
        y, p = f["y"], f["full"]
        bank = {k: f[k] for k in ("motion", "gear", "full")}
    i, j, k = pair(z["slow"], side)
    m = len(i)
    a, b = idx[i, j], idx[i, k]
    assert min(a.min(), b.min()) >= 0
    both = y[a] & y[b]
    dist, place, links = geometry(h, g, i, j, k)
    pred = {key: pr[a] * pr[b] for key, pr in bank.items()}
    who = np.r_[a, b]
    other = np.r_[b, a]
    index = np.r_[i, i]
    target = y[who]
    active = y[other]
    x = forms["full"]
    together = np.c_[x[who], np.tile(place, (2, 1))]
    designs = dict(given=x[who], distance=together)
    for name, l in links.items():
        designs[name] = np.c_[together, np.tile(l, (2, 1))]
    raw = {key: np.zeros(2 * m) for key in designs}
    # Static direct predictor uses the same pair, with order-invariant averages.
    direct = np.c_[0.5 * (x[a] + x[b]), place, links["view"]]
    pred["direct"] = np.zeros(m)
    for num, (tr, te) in enumerate(partners(d, r, n, "both", True)):
        use = tr[index] & active
        test = te[index]
        if not test.any():
            continue
        for key, mat in designs.items():
            raw[key][test] = binary(mat[use], target[use], mat[test])
        pred["direct"][te[i]] = binary(direct[tr[i]], both[tr[i]], direct[te[i]])
        if num % 30 == 0:
            print(side, num, flush=True)
    for key, prob in raw.items():
        assert (prob > 0).all()
        pred[key] = (prob[:m] * p[b] + prob[m:] * p[a]) / 2
    for q in pred.values():
        assert np.all((q > 0) & (q < 1))
    np.savez(OUT / f"startpair-{side}-local.npz", i=i, j=j, k=k, both=both, dist=dist, **pred)
    rows = []
    for scope, mask in dict(
        all=i >= 0, core=r[i] < n, extra=r[i] >= n, near=dist <= 700, far=dist > 700, linked=z["ok"][i]
    ).items():
        f = d.iloc[r[i[mask]]]
        w = np.ones(len(f)) / len(f)
        truth = both[mask]
        for key, ref in [
            ("full", "motion"),
            ("full", "gear"),
            ("given", "full"),
            ("distance", "given"),
            ("view", "distance"),
            ("view", "lag"),
            ("view", "peer"),
            ("view", "full"),
            ("view", "direct"),
        ]:
            lhs = pred[key][mask]
            rhs = pred[ref][mask]
            loss = (lhs - truth) ** 2
            diff = (rhs - truth) ** 2 - loss
            rows.append(
                dict(
                    side=["T", "CT"][side],
                    scope=scope,
                    model=key,
                    ref=ref,
                    n=len(f),
                    hits=truth.sum(),
                    rate=truth.mean(),
                    forecast=lhs.mean(),
                    baseline=rhs.mean(),
                    brier=loss.mean(),
                    gain=diff.mean(),
                    **compare(f, diff, w),
                )
            )
    return rows


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    g, t = data()
    z = read()
    rows = [row for side in (0, 1) for row in study(d, h, n, g, t, z, side)]
    pd.DataFrame(rows).to_csv(OUT / "startpair.csv", index=False)


if __name__ == "__main__":
    main()
