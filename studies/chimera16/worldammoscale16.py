"""Matched gate contrasts and conditional target swaps. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldammogate16 import OUT, compare, evaluate, gated, joint, main, test


def assess(d, rid, s, stable, x, g, dst, y, t, block):
    n = len(y)
    active = y < 10
    series = d.series.to_numpy()[rid]
    ids = np.unique(series, return_inverse=True)[1]
    count = np.bincount(ids)
    sample = np.random.default_rng(16).integers(len(count), size=(3000, len(count)))
    rows = []
    z = np.c_[x, block[g]]
    # With +/-1 coding, scaling by ten gives the half-contrast a 0.01 ridge penalty.
    matched = np.c_[z, 10 * (2 * stable[g].astype(float) - 1)]
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"].to_numpy()[rid], return_inverse=True)[1])]:
        args = (g, dst, y, series, fold)
        add = joint(np.c_[z, stable[g]], *args)
        weak = joint(matched, *args)
        shared = gated(z, *args, stable, shared=True)
        state = gated(z, *args, stable)
        alt = gated(z, *args, stable, start=2.0)
        both = gated(matched, *args, stable, shared=True)

        def combine(shooter, targets):
            mass = targets[:, :10]
            return np.c_[mass / mass.sum(1, keepdims=True) * (1 - shooter[:, 10:]), shooter[:, 10]]

        models = dict(
            add=add,
            weak=weak,
            shared=shared,
            state=state,
            alt=alt,
            both=both,
            hybrid=combine(add, state),
            opposite=combine(state, add),
        )
        losses = {}
        for name, p in models.items():
            np.testing.assert_allclose(p.sum(1), 1)
            losses[name] = -np.log(p[np.arange(n), y])
        for name, ref in [
            ("add", "add"),
            ("weak", "add"),
            ("shared", "add"),
            ("state", "shared"),
            ("state", "weak"),
            ("alt", "state"),
            ("both", "weak"),
            ("state", "both"),
            ("hybrid", "add"),
            ("opposite", "add"),
        ]:
            p = models[name]
            q = p[:, :10].sum(1)
            confidence = p[:, :10].max(1)
            best = p[:, :10].argmax(1)
            loss = losses[name]
            diff = loss - losses[ref]
            sums = np.bincount(ids, weights=diff)
            lo, hi = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
            rank = np.lexsort((s, -confidence, rid))
            pick = rank[np.r_[True, np.diff(rid[rank]) != 0]]
            assert len(pick) == len(d)
            for volume in (0.1, 0.2, 0.3):
                call = []
                for f in np.unique(fold):
                    pool = pick[fold[pick] == f]
                    call.extend(pool[np.argsort(-confidence[pool], kind="stable")[: round(volume * len(pool))]])
                call = np.asarray(call)
                if name == "add":
                    if volume == 0.1:
                        frozen = {}
                    frozen[volume] = call
                fixed = frozen[volume]
                good = call[y[call] == best[call]]
                rows.append(
                    dict(
                        split=split,
                        model=name,
                        reference=ref,
                        volume=volume,
                        nll=loss.mean(),
                        delta=diff.mean(),
                        low=lo,
                        high=hi,
                        activation_brier=((q - active) ** 2).mean(),
                        target_nll=-np.log(p[active, y[active]] / q[active]).mean(),
                        outside=q[~stable].sum(),
                        calls=len(call),
                        expected=confidence[call].sum(),
                        hits=len(good),
                        false=len(call) - len(good),
                        half=(t[good] >= 32).sum(),
                        fixed_hits=(best[fixed] == y[fixed]).sum(),
                        fixed_changed=(best[fixed] != add[fixed, :10].argmax(1)).sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "worldammoscale16_scores.csv", index=False, float_format="%.10f")


def run(d, now, *args):
    return compare(
        d,
        now,
        *args,
        extension=partial(evaluate, now=now, with_time=True, extension=partial(test, extension=assess)),
        all_pairs=True,
    )


if __name__ == "__main__":
    main(extension=run)
