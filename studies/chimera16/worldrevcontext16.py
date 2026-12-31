"""Do time, side and equipment alter the predictive value of a casualty? Development only."""

from functools import partial

import numpy as np
from scipy.special import expit
from worldrevresource16 import fit, joint, main, prepare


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
    observed = index == target[rows]
    branch = np.r_[labels[u, slot], np.full(rev.sum(), 4)]
    code = np.eye(5)[branch, 1:]
    sign = np.where(branch == 3, 1.0, -1.0)
    assert (observed.sum() == 592) and (branch > 0).all()
    x = design.copy()
    x[:, [4, 5, 7, 8]] = total.reshape(n, 4)
    ct = 2 * x[:, 1] - 1
    elapsed = x[:, 2] * 100 + 0.25
    clock = (elapsed - 45) / 30
    gap = x[:, 5] - x[:, 8]
    gear = gap / 2
    strength = x[:, 3] - x[:, 6]
    print(split, np.quantile(elapsed, [0, 0.25, 0.5, 0.75, 1]), np.unique(strength, return_counts=True))
    state = np.c_[x, ct * clock, ct * gear, clock * gear, ct * clock * gear]
    features = dict(side=ct, time=clock, equipment=gear, side_clock=ct * clock)
    cont = np.column_stack(list(features.values()))

    # Only one possible next death per scenario. No-kill branch uses the baseline logit.
    def value(base, add):
        v = np.c_[code, add]
        obs = np.zeros((n, v.shape[1]))
        obs[rows[observed]] = v[observed]
        w = base.shape[1]
        _, co = fit(np.c_[base, obs], y, None, ids, masks=masks, coefficients=True)
        origin = (base * co[:, :w]).sum(1)
        conditional = expit(origin[rows] + (v * co[rows, w:]).sum(1))
        return timed[:, 200] * expit(origin) + np.bincount(rows, weights=weights * conditional, minlength=n)

    empty = np.empty((len(rows), 0))
    pred = dict(original=value(x, empty), constant=value(state, empty), direct=fit(state, y, None, ids, masks=masks))
    for name, v in features.items():
        pred[name] = value(state, sign * v[rows])
    context = sign[:, None] * cont[rows]
    pred["context"] = value(state, context)
    pred["flex"] = value(state, np.c_[context, cont[rows]])
    for name, v in extra.items():
        res = np.vstack([v, v[rev]])
        pred[name] = value(state, np.c_[context, res, (res[:, :, None] * cont[rows, None, :]).reshape(len(rows), -1)])
    pairs = [
        ("constant", "original"),
        ("constant", "direct"),
        ("context", "constant"),
        ("context", "original"),
        ("flex", "context"),
        ("actual", "context"),
        ("actual", "swap"),
        ("actual", "mean"),
    ] + [(name, "constant") for name in features]
    for a, b in pairs:
        report("winner", a, b, (pred[a] - y) ** 2, (pred[b] - y) ** 2)
    scopes = dict(
        all=np.ones(n, bool),
        CT=ct == 1,
        T=ct == -1,
        early=elapsed < 30,
        late=elapsed >= 60,
        behind=gap < 0,
        confident=None,
    )
    for label, mask in scopes.items():
        if label not in ("all", "confident"):
            report(label, "context", "constant", (pred["context"] - y) ** 2, (pred["constant"] - y) ** 2, subset=mask)
        for name, prob in pred.items():
            assert ((prob >= 0) & (prob <= 1)).all()
            conf = np.maximum(prob, 1 - prob)
            keep = mask if mask is not None else conf >= 0.75
            correct = (prob >= 0.5) == y
            calls.append(
                dict(
                    split=split,
                    model=name,
                    scope=label,
                    n=keep.sum(),
                    correct=correct[keep].sum(),
                    expected=conf[keep].sum(),
                    errors=(~correct[keep]).sum(),
                    brier=((prob[keep] - y[keep]) ** 2).mean(),
                    wins=y[keep].sum(),
                    predicted=prob[keep].sum(),
                )
            )


if __name__ == "__main__":
    main(prepare=partial(prepare, extension=compare), quarter=True, prefix="worldrevcontext16")
