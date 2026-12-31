"""Integrate predicted victim health and equipment into winner probabilities. Development only."""

from functools import partial

import numpy as np
from scipy.special import expit
from worldrevaccess16 import build, main
from worldrevenge16 import fit, joint, rotate


def prepare(d, now, past, age, live, k, u, i, j, full, *, updated, extension=None):
    resources = updated[:, :, [5, 7]] / np.array([100, 5000])
    resources[~live] = 0
    assert (resources >= 0).all() and (resources[:, :, 0] <= 1).all()
    side = np.arange(10) // 5
    same = live & (side == k[:, None] // 5)
    enemy = live & ~same
    total = np.stack([(resources * mask[:, :, None]).sum(1) for mask in (same, enemy)], axis=1)
    mean = np.stack([total[:, h] / mask.sum(1)[:, None] for h, mask in enumerate((same, enemy))], axis=1)
    peer = rotate(live)
    assert (peer[u, j] != j).all() and (peer[u, j] // 5 == j // 5).all()
    sign = np.where(enemy[u, j], 1.0, -1.0)[:, None]
    assert (enemy[u, j] == same[u, i]).all()
    bank = dict(actual=resources[u, j], swap=resources[u, peer[u, j]], mean=mean[u, enemy[u, j].astype(int)])
    extra = {key: val * sign for key, val in bank.items()}
    return build(
        d,
        now,
        past,
        age,
        live,
        k,
        u,
        i,
        j,
        full,
        updated=updated,
        extension=partial(extension or compare, total, extra),
    )


def compare(total, extra, z, split, masks, ids, full, u, slot, first, labels, truth, lag, y, design, p, report, calls):
    n = len(y)
    rev = labels[u, slot] == 1
    late = (truth == 1) & (lag >= 32)
    target = np.where(late, first + 100, np.where(first == 100, 200, first))
    expanded = np.vstack([np.c_[z, np.zeros_like(z)], np.c_[z[rev], z[rev]]])
    rows = np.r_[u, u[rev]]
    index = np.r_[slot, slot[rev] + 100]
    timed = joint(expanded, rows, index, target, masks, slots=200)
    weights = timed[rows, index]
    actual = index == target[rows]
    np.testing.assert_array_equal(rows[actual].size, 592)
    np.testing.assert_allclose(np.bincount(rows, weights=weights, minlength=n) + timed[:, 200], 1)

    def aggregate(values):
        out = np.zeros((n, values.shape[1]))
        np.add.at(out, rows, values)
        return out

    branch = np.r_[labels[u, slot], np.full(rev.sum(), 4)]
    code = np.eye(5)[branch, 1:]
    np.testing.assert_array_equal(aggregate(code * actual[:, None]), np.eye(5)[np.where(late, 4, truth), 1:])
    data = {name: np.vstack([v, v[rev]]) for name, v in extra.items()}
    observed = aggregate(data["actual"] * actual[:, None])
    for field, name in enumerate(["hp", "equipment"]):
        for ref in ["mean", "swap"]:

            def error(key, field=field):
                return (aggregate(data[key] * weights[:, None])[:, field] - observed[:, field]) ** 2

            report(name, "actual", ref, error("actual"), error(ref))
    # Match the winner baselines on the same landmark team resources.
    x = design.copy()
    x[:, [4, 5, 7, 8]] = total.reshape(n, 4)
    w = x.shape[1]
    result = {"direct": fit(x, y, None, ids, masks=masks)}
    bank = dict(
        event=code,
        mean=np.c_[code, data["mean"]],
        swap=np.c_[code, data["swap"]],
        actual=np.c_[code, data["actual"]],
        hp=np.c_[code, data["actual"][:, 0]],
        gear=np.c_[code, data["actual"][:, 1]],
    )
    for name, features in bank.items():
        realized = aggregate(features * actual[:, None])
        _, co = fit(np.c_[x, realized], y, None, ids, masks=masks, coefficients=True)
        base = (co[:, :w] * x).sum(1)

        def integrate(v, co=co, base=base):
            value = expit(base[rows] + (co[rows, w:] * v).sum(1))
            return timed[:, 200] * expit(base) + np.bincount(rows, weights=weights * value, minlength=n)

        result[name] = integrate(features)
        if name == "actual":
            result["test_swap"] = integrate(bank["swap"])
            result["test_mean"] = integrate(bank["mean"])
    for a, b in [
        ("event", "direct"),
        ("actual", "direct"),
        ("actual", "event"),
        ("actual", "mean"),
        ("actual", "swap"),
        ("actual", "test_swap"),
        ("actual", "test_mean"),
        ("hp", "event"),
        ("gear", "event"),
    ]:
        report("winner", a, b, (result[a] - y) ** 2, (result[b] - y) ** 2)
    for name, prob in result.items():
        assert ((prob >= 0) & (prob <= 1)).all()
        for label, mask in [("all", np.ones(n, bool)), ("confident", (prob >= 0.75) | (prob <= 0.25))]:
            confidence = np.maximum(prob, 1 - prob)
            hit = (prob >= 0.5) == y
            calls.append(
                dict(
                    split=split,
                    model=name,
                    scope=label,
                    n=mask.sum(),
                    correct=hit[mask].sum(),
                    expected=confidence[mask].sum(),
                    errors=(~hit[mask]).sum(),
                    brier=((prob[mask] - y[mask]) ** 2).mean(),
                )
            )


if __name__ == "__main__":
    main(prepare=prepare, quarter=True, prefix="worldrevresource16")
