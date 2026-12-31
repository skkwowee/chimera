"""Nested pair forecast stacking and useful lead time. Development only."""

import numpy as np
from scipy.special import expit
from worldrevenge16 import fit, joint, main


def study(split, masks, ids, full, u, slot, first, labels, truth, lag, y, design, p, report, calls):
    n = len(y)
    ix = np.arange(n)

    def mass(prob):
        return np.column_stack([(prob * (labels == c)).sum(1) for c in range(4)])

    outer = mass(p)
    result = {"direct": fit(design, y, None, ids, masks=masks)}
    for name in ["pooled", "stack", "linked"]:
        result[name] = np.full(n, np.nan)
    w = design.shape[1]
    code = np.eye(4)[:, 1:]
    _, co = fit(np.c_[design, code[truth]], y, None, ids, masks=masks, coefficients=True)
    result["linked"] = (outer * expit((design * co[:, :w]).sum(1, keepdims=True) + co[:, w:] @ code.T)).sum(1)
    # Each inner model excludes the entire outer test set. Score only inner held series.
    for tr, te in masks:
        assert not np.isin(ids[tr], ids[te]).any()
        bins = ids % 3
        inner = [(tr & (bins != b), tr & (bins == b)) for b in range(3)]
        assert all(t.any() and h.any() for t, h in inner)
        keep = tr[u]
        r = tr.cumsum() - 1
        pred = joint(full[keep], r[u[keep]], slot[keep], first[tr], [(a[tr], b[tr]) for a, b in inner], slots=100)
        z = outer.copy()
        z[tr] = np.column_stack([(pred * (labels[tr] == c)).sum(1) for c in range(4)])
        np.testing.assert_allclose(z[tr | te].sum(1), 1)
        for name, extra in [("stack", z[:, 1:]), ("pooled", np.c_[z[:, 1] + z[:, 2], z[:, 3]])]:
            result[name][te] = fit(np.c_[design, extra], y, None, ids, masks=[(tr, te)])[te]
    assert np.isfinite(list(result.values())).all()
    for a, b in [("stack", "direct"), ("linked", "direct"), ("linked", "stack"), ("stack", "pooled")]:
        report("winner", a, b, (result[a] - y) ** 2, (result[b] - y) ** 2)
    # Duplicate only candidate returns. A second logit competes for late returns.
    rev = labels[u, slot] == 1
    late = (truth == 1) & (lag >= 32)
    target = np.where(late, first + 100, np.where(first == 100, 200, first))
    extended = np.vstack([np.c_[full, np.zeros_like(full)], np.c_[full[rev], full[rev]]])
    timed = joint(extended, np.r_[u, u[rev]], np.r_[slot, slot[rev] + 100], target, masks, slots=200)

    def named(prob):
        v = np.zeros((n, 10))
        v[u[rev], slot[rev] // 10] = prob[u[rev], slot[rev]]
        return v

    actual = named(np.eye(101)[first]) * late[:, None]
    anyprob = named(p)
    later = named(timed[:, 100:200])
    assert actual.sum() == late.sum()
    # Scaling preserves ranking within each fold.
    baseline = np.zeros_like(anyprob)
    for tr, te in masks:
        baseline[te] = anyprob[te] * late[tr].sum() / (truth[tr] == 1).sum()

    def loss(x):
        return ((x - actual) ** 2).sum(1) + (x.sum(1) - late) ** 2

    report("late", "timed", "scaled", loss(later), loss(baseline))
    direct = joint(full[rev], u[rev], slot[rev] // 10, np.where(late, first // 10, 10), masks)[:, :10]
    report("late", "timed", "direct", loss(later), loss(direct))
    for name, prob in [("timed", later), ("scaled", baseline), ("direct", direct)]:
        choice = prob.argmax(1)
        confidence = prob[ix, choice]
        for budget in [100, 220]:
            sel = np.argsort(-confidence)[:budget]
            hit = actual[sel, choice[sel]] > 0
            calls.append(
                dict(
                    split=split,
                    model=name,
                    budget=budget,
                    positive=late.sum(),
                    correct=hit.sum(),
                    expected=confidence[sel].sum(),
                    early=((truth[sel] == 1) & ~late[sel]).sum(),
                    wrong=(late[sel] & ~hit).sum(),
                    no_trade=(truth[sel] != 1).sum(),
                    median_seconds=np.median(lag[sel][hit]) / 64,
                )
            )
    print(split, calls[-4:], flush=True)


if __name__ == "__main__":
    main(extension=study)
