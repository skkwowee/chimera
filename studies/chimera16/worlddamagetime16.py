"""Partition fatal hits by timing and pool intervention intercepts. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from scipy.special import expit, softmax
from worlddamageseq16 import OUT, fit, run, sequence


def timing(
    split, u, obs, w, fold, z, other, rev, death, immediate, label, swap, scores, cond, wins, use, audit, score, counts
):
    assert (immediate <= death).all()
    assert not label[immediate, :3].any()
    live = obs[~immediate[obs]]
    fatal = obs[death[obs]]
    killed = obs[immediate[obs]]
    duel = z[:, [2, 3, 4, 5, 6, -4, -3, -2, -1]]
    feat = np.c_[duel, other, other[rev]]

    def binary(mat, i, target):
        co = fit(mat[i], target[i], np.arange(len(i)), w[:, u[i]], True, pen=30)
        return expit((mat * co[fold[u]]).sum(1))

    instant = binary(np.c_[np.ones(len(u)), duel], fatal, immediate)
    # Sparse branches can have no positives in a training fold. Use a smoothed fold rate.
    mass = w[:, u[killed]]
    rescue = ((mass @ label[killed, 3] + 0.5) / (mass.sum(1) + 1))[fold[u]]
    instant_branch = np.zeros_like(label, dtype=float)
    instant_branch[:, 3] = rescue
    for name, subset in [("immediate", immediate), ("later", death & ~immediate), ("alive", ~death)]:
        i = obs[subset[obs] & use[u[obs]]]
        counts.append(
            dict(
                split=split,
                branch=name,
                reads=len(i),
                repeat=label[i, 0].sum(),
                assist=label[i, 1].sum(),
                returned=label[i, 2].sum(),
                rescue=label[i, 3].sum(),
                instant_expected=instant[i].sum() if name != "alive" else 0,
            )
        )

    def forecast(i, pooled):
        # fit() leaves the first coefficient unpenalized. Share it across both teammate events.
        def matrix(idx, status):
            block = np.c_[np.ones(len(idx)), status, feat[idx]]
            mat = (block[:, None, None, :] * np.eye(4)[None, :, :, None]).reshape(len(idx) * 4, -1)
            if pooled:
                k = block.shape[1]
                mat = np.c_[mat[:, k] + mat[:, 3 * k], mat[:, k] - mat[:, 3 * k], np.delete(mat, [k, 3 * k], axis=1)]
            return mat

        co = fit(matrix(i, death[i]), label[i].ravel(), np.repeat(np.arange(len(i)), 4), w[:, u[i]], True, pen=30)

        def predict(f):
            logits = matrix(np.arange(len(u)), np.full(len(u), f)).reshape(len(u), 4, -1)
            raw = np.einsum("ijk,ik->ij", logits, co[fold[u]])
            return softmax(np.c_[raw, np.zeros(len(u))], axis=1)[:, :4]

        return predict(0), predict(1)

    a, b = forecast(obs, True)
    score("pooled", a, b)
    for name, pooled in [("timed", False), ("combined", True)]:
        a, b = forecast(live, pooled)
        mix = b * (1 - instant[:, None]) + instant_branch * instant[:, None]
        score(name, a, mix)
        if pooled:
            score("swapped", a[swap], mix[swap])
    return [("combined", k) for k in ["team", "timed", "pooled", "swapped"]] + [("pooled", "team"), ("timed", "team")]


if __name__ == "__main__":
    audit = []
    counts = []
    run(partial(sequence, audit=audit, extension=partial(timing, counts=counts)), "worlddamagetime16", sequence=True)
    for k, values in [("roles", audit), ("branches", counts)]:
        pd.DataFrame(values).to_csv(OUT / f"worlddamagetime16_{k}.csv", index=False, float_format="%.10f")
