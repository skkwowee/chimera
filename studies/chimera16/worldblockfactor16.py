"""Separate first-hit pair selection and damage direction. Development only."""

import numpy as np
from scipy.special import expit
from worldblocked16 import project
from worldbroad16 import fit
from worldnewhit16 import main as run


def factor(x, predict, u, s, rev, quiet, label, total, w, fold):
    ref = predict(x)
    idx = np.flatnonzero(quiet & (s < 5))
    other = rev[idx]
    assert len(idx) * 2 == quiet.sum()
    row = u[idx]
    clocks, h = np.unique(row, return_inverse=True)
    observed = label[idx] | label[other]
    assert observed.sum() == label.sum()
    prior = ref[idx] + ref[other]
    share = ref[idx] / prior.clip(1e-15)

    def direction(features, pen):
        co = fit(
            features[observed], label[idx[observed]], np.arange(observed.sum()), w[:, row[observed]], True, pen=pen
        )
        return expit((features * co[fold[row]]).sum(1))

    def duel(features):
        coef = np.vstack([fit(features, observed, h, w[l : l + 5, clocks], True, pen=32) for l in range(0, len(w), 5)])
        z = np.exp((features * coef[fold[row]]).sum(1))
        return z / (1 + np.bincount(row, z, minlength=w.shape[1])[row])

    def combine(mass, frac):
        pred = np.zeros_like(ref)
        pred[idx] = mass * frac
        pred[other] = mass * (1 - frac)
        assert (total(pred) <= 1 + 1e-9).all() and (pred >= 0).all()
        return pred

    a, b = x[idx], x[other]
    diff = a - b
    contrast = np.c_[np.ones(len(a)), diff[:, 1:]]
    choice = direction(contrast, 32)
    light = direction(contrast, 8)
    orient = direction(a, 32)
    canonical = duel(a)
    symmetric = duel(np.c_[(a + b) / 2, np.abs(diff[:, 1:])])
    # Replace just the total hit probability while keeping relative pair shares.
    occurrence = prior * np.bincount(row, symmetric, minlength=w.shape[1])[row] / total(ref)[row].clip(1e-15)
    models = {
        "full": ref,
        "direction": combine(prior, choice),
        "light": combine(prior, light),
        "oriented": combine(prior, orient),
        "pair": combine(symmetric, share),
        "split": combine(symmetric, choice),
        "canonical": combine(canonical, choice),
        "occurrence": combine(occurrence, share),
    }
    tests = (
        [(key, "full") for key in models if key != "full"]
        + [("split", key) for key in ["direction", "pair", "canonical"]]
        + [("pair", "occurrence"), ("direction", "light"), ("direction", "oriented")]
    )
    return models.items(), tests


if __name__ == "__main__":
    run(project, "worldblockfactor16", direction=True, factor=factor)
