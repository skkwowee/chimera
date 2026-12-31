"""Substitute event forecasts while keeping winner heads fixed. Development only."""

from functools import partial

import numpy as np
from scipy.spatial.distance import pdist
from worldrevmatched16 import main, prepare


def audit(buffer, x, y, branch, ids, masks, split, result, report, calls):
    n = len(y)
    peer = np.arange(n)
    frequency = np.zeros((n, 5))
    for tr, te in masks:
        frequency[te] = np.bincount(branch[tr], minlength=5) / tr.sum()
        # Pair within series to preserve the unit of bootstrap resampling.
        groups = np.c_[ids, x[:, [1, 3, 6]]]
        context = x[:, [2, 4, 5, 7, 8]]
        scaled = context / context[tr].std(0).clip(min=0.05)
        for key in np.unique(groups[te], axis=0):
            r = np.where(te & (groups == key).all(1))[0]
            a, b = np.triu_indices(len(r), 1)
            distances = pdist(scaled[r])
            for idx in distances.argsort():
                i, j = r[a[idx]], r[b[idx]]
                if peer[i] == i and peer[j] == j:
                    peer[i], peer[j] = j, i
        assert te[peer[te]].all()
    sel = peer != np.arange(n)
    np.testing.assert_array_equal(peer[peer], np.arange(n))
    np.testing.assert_array_equal(groups, groups[peer])
    print(
        split, "matched", sel.sum(), "median abs context gap", np.median(abs(context[sel] - context[peer[sel]]), axis=0)
    )
    mass = buffer[:, :, 0]
    value = buffer[:, :, 1]
    mass = mass / mass.sum(2, keepdims=True)
    donor = mass[:, peer]

    # Retain progressively more information about the recipient fight.
    def replace(q, r, parts):
        out = np.zeros_like(q)
        for cols in parts:
            out[:, :, cols] = r[:, :, cols] * (
                q[:, :, cols].sum(2, keepdims=True) / r[:, :, cols].sum(2, keepdims=True)
            )
        return out

    freq = np.broadcast_to(frequency, mass.shape)
    tests = dict(current=mass, frequency=freq, swap=donor)
    for name, ref in [("swap", donor), ("frequency", freq)]:
        tests[name + "_keep_kill"] = replace(mass, ref, [[0], [1, 2, 3, 4]])
        tests[name + "_keep_side"] = replace(mass, ref, [[0], [3], [1, 2, 4]])
        tests[name + "_keep_target"] = replace(mass, ref, [[0], [3], [2], [1, 4]])
        tests[name + "_keep_mix"] = replace(ref, mass, [[0], [1, 2, 3, 4]])
    pred = {}
    for key, prob in tests.items():
        np.testing.assert_allclose(prob.sum(2), 1, atol=1e-8)
        pred[key] = (prob * value).sum(2).mean(0)
    np.testing.assert_allclose(pred["current"], result["integrated"], atol=1e-6)
    for name in ["swap", "frequency"]:
        mask = sel if name == "swap" else np.ones(n, bool)
        keys = [name, name + "_keep_kill", name + "_keep_side", name + "_keep_target", "current"]
        for a, b in list(zip(keys[1:], keys[:-1], strict=True)) + [
            ("current", name),
            ("current", name + "_keep_mix"),
            ("current", name + "_keep_kill"),
        ]:
            report("winner", a, b, (pred[a] - y) ** 2, (pred[b] - y) ** 2, subset=mask)
        for key in keys + [name + "_keep_mix"]:
            prob = pred[key]
            conf = np.maximum(prob, 1 - prob)
            for cutoff in [0.5, 0.75]:
                use = mask & (conf >= cutoff)
                hits = use & ((prob >= 0.5) == y)
                calls.append(
                    dict(
                        split=split,
                        control=name,
                        model=key,
                        cutoff=cutoff,
                        n=use.sum(),
                        correct=hits.sum(),
                        errors=use.sum() - hits.sum(),
                        expected=conf[use].sum(),
                        brier=((prob[use] - y[use]) ** 2).mean(),
                    )
                )


if __name__ == "__main__":
    main(prepare=partial(prepare, audit=audit), quarter=True, prefix="worldrevswap16")
