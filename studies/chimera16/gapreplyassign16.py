"""Which remaining player takes the next kill, given a first and second death?

Train a conditional choice model among live opposing directed pairs, removing
the hypothetical first victim. Give each candidate second killer a score for
its matchup and a bias for its role relative to the opening. Learn both from
training windows with a strict second kill. At test time sum over every
hypothetical opener. The feed-forward calculation never observes a death.
Use the same chances of an opening and follow-up as gapreplymix16.

The four possible roles are same killer, allied shooter, opposing trade
and opposing kill elsewhere. They partition eligible second pairs. Their
weights can be summed with row and column totals over a 10 by 10 matrix.
"""

import numpy as np
import pandas as pd
from gapdouble16 import setup
from gaplanehold16 import transfer
from gapopener16 import build, softmax
from gapreplynet16 import NET
from gapreplytiming16 import timeline
from history16 import OUT, development, folds, load_forecasts
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler


def groups(p, ids):
    """Sum scores of surviving pairs for each first killer a and victim b."""

    def mass(x):
        return np.bincount(10 * local + x, p, minlength=10 * n).reshape(n, 10)

    local, a, b = ids
    n = local.max() + 1
    outgoing = mass(a)
    incoming = mass(b)
    team = outgoing.reshape(n, 2, 5).sum(2)

    x = outgoing[local, a] - p
    y = team[local, a // 5] - incoming[local, b] - x
    z = incoming[local, a] - p.reshape(-1, 2)[:, ::-1].ravel()
    w = team[local, b // 5] - outgoing[local, b] - z
    return np.c_[x, y, z, w].clip(min=0)


def choice_data(x, r, a, b, t):
    k = t["killer"][r]
    v = t["victim"][r]
    mask = (t["reply"][r] > 0) & (a != v) & (b != v)
    who = (a == t["second_killer"][r]) & (b == t["second_victim"][r])
    role = np.select([a == k, a // 5 == k // 5, b == k], [0, 1, 2], default=3)
    np.testing.assert_array_equal(role[mask & who] + 1, t["reply"][r[mask & who]])
    np.testing.assert_array_equal(np.bincount(r[mask], who[mask], minlength=len(t["reply"])), t["reply"] > 0)
    return r[mask], x[mask], role[mask], who[mask]


def fit(data, tr, test):
    r, x, role, target = data
    u = np.isin(r, tr)
    g = r[u]
    sc = StandardScaler()
    z = sc.fit_transform(x[u])
    design = np.c_[z, np.eye(4)[role[u]]].astype(float)
    label = target[u]
    penalty = np.r_[np.full(z.shape[1], 30.0), np.ones(4)]

    def objective(beta):
        p = softmax(design @ beta, g)
        return -np.log(p[label]).sum() + 0.5 * (penalty @ beta**2), (p - label) @ design + penalty * beta

    result = minimize(objective, np.zeros(design.shape[1]), method="L-BFGS-B", jac=True)
    assert result.success
    params = result.x
    # Bound exponentials for hypothetical matches outside training support.
    score = np.exp(np.clip(sc.transform(test) @ params[:-4], -12, 12))
    return score, np.exp(params[-4:])


def wrong_actor(r, a, b):
    active = np.bincount(10 * r + a, minlength=10 * (r.max() + 1)).reshape(-1, 10) > 0
    actor = a.copy()
    for step in range(4, 0, -1):
        v = 5 * (a // 5) + (a + step) % 5
        ok = active[r, v]
        actor[ok] = v[ok]
    key = 100 * r + 10 * a + b
    perm = 100 * r + 10 * actor + b
    order = key.argsort()
    np.testing.assert_array_equal(key[order], np.sort(perm))
    return order[np.searchsorted(key[order], perm)]


def marginal(local, a, b, first, follow, edge, bias):
    role = groups(edge, (local, a, b)) * bias
    norm = role.sum(1)
    need = follow > 0
    assert (norm[need] > 0).all()
    role[~need] = 0
    factor = first * follow / np.where(need, norm, 1)
    by_pair = role * factor[:, None]
    np.testing.assert_allclose(by_pair.sum(1), first * follow, atol=1e-10)
    start = np.flatnonzero(np.r_[True, np.diff(local) > 0])
    joint = np.add.reduceat(np.c_[first * (1 - follow), by_pair].reshape(-1, 10), start // 2, axis=0)
    path = np.c_[1 - joint.sum(1), joint]

    # Reverse the summation. For next pair u,v, a prior kill by u
    # must not remove v, and a prior kill by v must not remove u.
    def summed(slot):
        return np.bincount(local * 10 + slot, factor, minlength=len(path) * 10).reshape(-1, 10)

    out, inc = summed(a), summed(b)
    team = out.reshape(-1, 2, 5).sum(2)

    def share(u, v, f):
        same = out[local, u] - f
        other = team[local, u // 5] - inc[local, v] - same
        return same.clip(min=0), other.clip(min=0)

    one, two = share(a, b, factor)
    three, four = share(b, a, factor.reshape(-1, 2)[:, ::-1].ravel())
    prob = edge * (np.c_[one, two, three, four] * bias).sum(1)
    np.testing.assert_allclose(np.bincount(local, prob), np.bincount(local, first * follow), atol=1e-9)
    return path, prob


def check():
    """Compare both marginalizations with explicit legal-pair enumeration."""
    rng = np.random.default_rng(16)
    for left in range(1, 6):
        for right in range(1, 6):
            i, j = np.indices((left, right)).reshape(2, -1)
            j += 5
            a, b = np.c_[i, j].ravel(), np.c_[j, i].ravel()
            p = rng.dirichlet(np.ones(len(a) + 1))[:-1]
            f = rng.random(len(a)) * np.where(a < 5, right > 1, left > 1)
            score = rng.uniform(0.1, 3, len(a))
            bias = np.tile(rng.uniform(0.1, 3, 4), (len(a), 1))
            paths, pairs = marginal(np.zeros_like(a), a, b, p, f, score, bias)
            expected = np.zeros_like(paths)
            expected[0, 0] = 1 - p.sum()
            next_pair = np.zeros_like(pairs)
            for k, (first, dead) in enumerate(zip(a, b, strict=True)):
                start = 1 + 5 * (first // 5)
                expected[0, start] += p[k] * (1 - f[k])
                if not f[k]:
                    continue
                role = np.select([a == first, a // 5 == first // 5, b == first], [0, 1, 2], default=3)
                weight = score * bias[k, role] * (a != dead) * (b != dead)
                joint = p[k] * f[k] * weight / weight.sum()
                np.add.at(expected[0], start + 1 + role, joint)
                next_pair += joint
            np.testing.assert_allclose(expected, paths, atol=1e-12)
            np.testing.assert_allclose(next_pair, pairs, atol=1e-12)


def main():
    check()
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, i, j, z, _, side = build(d, h)
    # Use paired logit differences in both directions. Retain symmetric
    # distance, closing, sight, past contact, smoke and projected path.
    base = z[:, [0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 13, 14, 15, 16, 17, 21, -3]]
    a, b = np.c_[i, j].ravel(), np.c_[j, i].ravel()
    side = side[:, [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 14, 16, 17, 19, 21, 23, 27, 33, 40, 41, 43]]
    x = np.c_[np.repeat(base, 2, axis=0), np.stack([side, -side], 1).reshape(len(a), -1), a < 5].astype("f")
    row = np.repeat(r, 2)
    t = timeline(h)
    data = choice_data(x, row, a, b, t)
    y = np.where(t["killer"] < 0, 0, 1 + t["reply"] + 5 * (t["killer"] // 5))
    rows = []
    for split in ("teams", "maps", "extra"):
        test = (row >= n) == (split == "extra")
        edge = np.full(len(row), np.nan)
        role = np.full((len(d), 4), np.nan)
        for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            select = np.isin(row, te)
            assert np.isnan(edge[select]).all()
            edge[select], role[te] = fit(data, tr, x[select])
        np.testing.assert_array_equal(np.isfinite(edge), test)
        idx, local = np.unique(row[test], return_inverse=True)
        u, v = a[test], b[test]
        edge = edge[test]
        bias = role[row[test]]
        wrong = wrong_actor(local, u, v)
        with (
            np.load(OUT / f"gapopener-{split}-local.npz") as first,
            np.load(OUT / f"gapreplychain-{split}-local.npz") as chain,
        ):
            for k, w in dict(r=row[test][::2], i=u[::2], j=v[::2]).items():
                np.testing.assert_array_equal(first[k], w)
                np.testing.assert_array_equal(chain[k], w)
            prior = first["first"].ravel()
            follow = 1 - chain["full"][:, :, 0].ravel()
        with np.load(OUT / f"gapreplymix-{split}-local.npz") as z:
            np.testing.assert_array_equal(idx, z["r"])
            pred = dict(full=z["full"])
        pairs = {}
        for name, score, factors in [
            ("choice", edge, bias),
            ("wrong", edge[wrong], bias),
            ("roles", np.ones_like(edge), bias),
            ("no_role", edge, np.ones_like(bias)),
        ]:
            pred[name], pairs[name] = marginal(local, u, v, prior, follow, score, factors)
            np.testing.assert_allclose(pred[name][:, [0, 1, 6]], pred["full"][:, [0, 1, 6]], atol=1e-10)
        np.savez_compressed(OUT / f"gapreplyassign-{split}-local.npz", r=idx, **pred)
        np.savez_compressed(
            OUT / f"gapreplysecond-{split}-local.npz",
            r=row[test][::2],
            i=u[::2],
            j=v[::2],
            **{k: z.reshape(-1, 2) for k, z in pairs.items()},
        )
        diff = setup(d, idx)
        err = {k: p - np.eye(11)[y[idx]] for k, p in pred.items()}
        for task, loss in [
            ("paths", {k: (v**2).sum(1) for k, v in err.items()}),
            ("count", {k: (v @ NET) ** 2 for k, v in err.items()}),
        ]:
            for key, score in loss.items():
                rows.append(dict(split=split, task=task, model=key, score=score.mean(), **diff(score - loss["choice"])))
        correct = (u == t["second_killer"][row[test]]) & (v == t["second_victim"][row[test]])
        np.testing.assert_array_equal(np.bincount(local, correct), t["reply"][idx] > 0)
        for field, slot, truth in [
            ("pair", 10 * u + v, 10 * t["second_killer"][idx] + t["second_victim"][idx]),
            ("killer", u, t["second_killer"][idx]),
        ]:
            width = 100 if field == "pair" else 10
            loss = {}
            for name, p in pairs.items():
                m = np.bincount(width * local + slot, p, minlength=len(idx) * width).reshape(-1, width)
                m = np.c_[1 - m.sum(1), m]
                loss[name] = ((m - np.eye(width + 1)[np.maximum(0, truth + 1)]) ** 2).sum(1)
            for key, score in loss.items():
                rows.append(
                    dict(split=split, task=field, model=key, score=score.mean(), **diff(score - loss["choice"]))
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapreplyassign.csv", index=False)
    print(out.query("model in ['full','wrong']").round(7).to_string(index=False))


if __name__ == "__main__":
    main()
