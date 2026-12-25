"""Couple predicted first new damage to casualty sets. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldbroad16 import OUT, compare, fit
from worldnewhit16 import main as run


def main():
    rows = []

    def coupling(
        split,
        meta,
        g,
        mask,
        w,
        fold,
        x,
        predict,
        u,
        s,
        v,
        quiet,
        label,
        clocks,
        h,
        sets,
        peer,
        prob,
        context,
        extra,
        target,
        y,
        winner,
        observed,
        basewin,
        gain,
    ):
        n = len(g)
        ix = np.arange(n)
        q = np.flatnonzero(quiet)
        row = u[q]
        a, b = s[q], v[q]
        side = (a >= 5).astype(int)
        truth = label[q]

        def total(z):
            return np.bincount(row, z, minlength=n)

        def states(dead):
            return dead[b].astype(int) + 2 * dead[a] + 4 * side

        def hist(z, key):
            return np.bincount(row * 8 + key, z, minlength=n * 8).reshape(n, 8)

        actual = hist(truth, sets[target[row], b].astype(int) + 2 * sets[target[row], a] + 4 * side)
        design = np.c_[context, extra[ix, target]]

        def head(tags):
            mat = np.c_[design, actual @ tags]
            beta = fit(mat, y * 0.998 + 0.001, ix, w, True, pen=30)[fold]
            k = context.shape[1]
            raw = (context * beta[:, :k]).sum(1)[:, None] + np.einsum("npf,nf->np", extra, beta[:, k : design.shape[1]])
            return raw, beta[:, design.shape[1] :] @ tags.T

        heads = [head(np.eye(2)[np.arange(8) // 4]), head(np.eye(8))]
        independent = predict(x)[q]
        baseline = basewin + (gain * np.c_[total(independent * (side == 0)), total(independent * (side == 1))]).sum(1)
        scores = {}

        def assess(name, features):
            if features is not None:
                mat = np.c_[x[q], features(target[row])]
                coef = np.vstack([fit(mat, truth, h, w[k : k + 5, clocks], True, pen=32) for k in range(0, len(w), 5)])
                co = coef[fold[row]]
                offset = (x[q] * co[:, : x.shape[1]]).sum(1)
            marginal = np.zeros(len(q))
            dist = np.zeros((n, 8))
            wins = np.zeros((n, 2))
            for j, dead in enumerate(sets):
                if features is None:
                    z = independent
                else:
                    val = np.exp(offset + (features(j) * co[:, x.shape[1] :]).sum(1))
                    z = val / (1 + total(val)[row])
                joint = prob[row, j] * z
                marginal += joint
                mass = hist(joint, states(dead))
                dist += mass
                for i, (raw, shift) in enumerate(heads):
                    wins[:, i] += expit(raw[:, j]) * (prob[:, j] - mass.sum(1)) + (
                        mass * expit(raw[:, [j]] + shift)
                    ).sum(1)
            assert (dist.sum(1) <= 1 + 1e-7).all() and np.all((wins >= 0) & (wins <= 1))
            np.testing.assert_allclose(total(marginal), dist.sum(1), atol=1e-8)
            if name == "independent":
                np.testing.assert_allclose(wins[:, 0], baseline, atol=1e-6)
            empty = (total(marginal) - total(truth)) ** 2
            team = dist.reshape(n, 2, 4).sum(2)
            scores[name] = np.c_[
                total((marginal - truth) ** 2) + empty,
                ((team - observed) ** 2).sum(1) + empty,
                ((dist - actual) ** 2).sum(1) + empty,
                ((dist[:, [3, 7]] - actual[:, [3, 7]]).sum(1)) ** 2,
                (wins - y[:, None]) ** 2,
            ]

        counts = sets.reshape(len(sets), 2, 5).sum(2)

        def features(src, dst, mode):
            def make(k):
                base = counts[k, 1 - side], counts[k, side]
                if mode == 0:
                    return np.column_stack(base)
                victim = sets[k, dst]
                if mode == 1:
                    return np.column_stack((*base, victim))
                shooter = sets[k, src]
                return np.column_stack((*base, victim, shooter, victim & shooter))

            return make

        assess("independent", None)
        assess("counts", features(a, b, 0))
        assess("victim", features(a, b, 1))
        assess("both", features(a, b, 2))
        assess("swap", features(peer[row, a], peer[row, b], 2))
        compare(
            rows,
            meta,
            g,
            mask,
            16,
            "coupling",
            split,
            scores,
            [("both", k) for k in scores if k != "both"] + [("victim", "counts")],
            ["pair", "side", "fate", "both_dead", "winner_side", "winner_fate"],
        )
        wins = {k: z[:, 5:] for k, z in scores.items()}
        wins["site"] = ((winner - y) ** 2)[:, None]
        wins["old"] = ((baseline - y) ** 2)[:, None]
        wins["side"] = scores["both"][:, 4:5]
        compare(
            rows,
            meta,
            g,
            mask,
            16,
            "round",
            split,
            wins,
            [("both", k) for k in ["site", "old", "side"]] + [("side", "site")],
            ["winner"],
        )
        print(split, mask.sum(), actual[mask][:, [3, 7]].sum(), flush=True)

    run(coupling=coupling)
    pd.DataFrame(rows).to_csv(OUT / "worldhitfate16.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
