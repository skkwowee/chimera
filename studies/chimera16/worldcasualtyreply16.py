"""Conditional reply and nested frequency correction on resolved kill sequences. Development only."""

from functools import partial

import numpy as np
from worldcasualtychain16 import fit, main, study


def replies(d, r, q, train, fold, valid, targets, truth, legal, cat, one, z, swap, options, a, b, xyz):
    ids = q[valid]
    first = targets[valid, 0].argmax(1)
    slots, second = np.where(legal[ids, first])
    row = ids[slots]
    label = targets[row, 1, second]
    np.testing.assert_array_equal(np.bincount(slots, weights=label), np.ones(len(ids)))
    X = z.reshape(len(q), 40, -1)

    proximity = np.exp(-np.linalg.norm(xyz[:, :, None] - xyz[:, None, :], axis=3) / 600)
    near = proximity[q[:, None, None], b[:, :, None], a[:, None, :]]
    extra_fields = [(cat == 1) * near, (cat == 1) * X[:, None, :, -1]]

    # Fit only on legal replies following the training example's observed first kill.
    def coefficients(extra):
        design = X[row, second]
        if extra:
            design = np.c_[design, np.eye(4)[cat[row, first[slots], second], :3]]
        if extra == 2:
            design = np.column_stack([design] + [m[row, first[slots], second] for m in extra_fields])
        return np.vstack(
            [
                fit(design, label, slots, train[l : l + 4, ids].astype(float), False, pen=30)
                for l in range(0, len(train), 4)
            ]
        )[fold]

    def combine(first_rates, reply_rates, allowed, category):
        w = reply_rates * allowed
        w /= w.sum(2, keepdims=True)
        w *= first_rates[:, :, None] / first_rates.sum(1)[:, None, None]
        return np.stack([(w * (category == s)).sum((1, 2)) for s in range(4)], 1)

    unresolved = options["base"][:, 4:]

    def extend(p):
        return np.c_[p * (1 - unresolved), unresolved]

    for extra, key in [(False, "legal"), (True, "reply"), (2, "support")]:
        co = coefficients(extra)
        rate = np.exp(np.einsum("nkd,nd->nk", X, co[:, : X.shape[2]]))[:, None, :]
        if extra:
            factor = np.exp(np.c_[co[:, X.shape[2] : X.shape[2] + 3], np.zeros(len(q))])
            rate = rate * factor[q[:, None, None], cat]
        if extra == 2:
            for col, field in enumerate(extra_fields):
                rate *= np.exp(field * co[:, col - 2, None, None])
        options[key] = extend(combine(one, rate, legal, cat))
        if extra == 1:
            options["wrong"] = extend(combine(one[q[:, None], swap], rate, legal, cat))
    # Split outer training series in two. Estimate class frequency ratios using
    # only inner out-of-fold probabilities of the reused first-edge model.
    series = np.unique(d.iloc[r].series.astype(str), return_inverse=True)[1]
    part = series[ids] % 2
    inner = np.repeat(train[:, ids], 2, axis=0) & (np.arange(2 * len(train))[:, None] % 2 != part)
    assert inner.sum(1).min() > 0
    idx = np.repeat(np.arange(len(ids)), 40)
    beta = np.vstack(
        [
            fit(
                X[ids].reshape(len(idx), -1),
                targets[ids, 0].ravel(),
                idx,
                inner[l : l + 4].astype(float),
                False,
                pen=30,
            )
            for l in range(0, len(inner), 4)
        ]
    )
    factors = []
    for l, mask in enumerate(train[:, ids]):
        sel = ids[mask]
        assert not inner[2 * l + part[mask], np.flatnonzero(mask)].any()
        rate = np.exp(np.einsum("nkd,nd->nk", X[sel], beta[2 * l + part[mask]]))
        pred = combine(rate, rate[:, None, :], legal[sel], cat[sel])
        factors.append((truth[sel, :4].sum(0) + 1) / (pred.sum(0) + 1))
    for key, name in [("same", "calibrated"), ("rotated", "rotated_cal")]:
        raw = options[key][:, :4] * np.asarray(factors)[fold]
        options[name] = extend(raw / raw.sum(1, keepdims=True))
    tests = [("reply", key) for key in ["same", "base", "legal", "wrong", "calibrated"]] + [
        ("calibrated", key) for key in ["same", "base", "rotated_cal"]
    ]
    values = [("reply", "direct"), ("reply", "same"), ("calibrated", "direct"), ("calibrated", "same")]
    tests.extend([("support", "reply"), ("support", "same")])
    values.append(("support", "direct"))
    return options, tests, values


if __name__ == "__main__":
    main(partial(study, extension=replies, prefix="worldcasualtyreply16"), edges=True)
