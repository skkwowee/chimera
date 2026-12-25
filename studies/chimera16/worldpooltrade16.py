"""Contact-weighted pooling for post-kill round outcomes. Development only."""

import numpy as np
import pandas as pd
from crocoiteeuclaseglintrate16 import gpu
from scipy.special import expit
from worldbroad16 import OUT, compare, fit
from worldreltrade16 import main as run


def main(ablate=None, prefix="worldpooltrade16", reference="contact", timed=False, audit=None, nested=None):
    rows = []

    def pool(
        inputs,
        split,
        meta,
        g,
        eligible,
        w,
        fold,
        row,
        p,
        actor,
        dead,
        current,
        after,
        role,
        designs,
        delta,
        y,
        context,
        extra,
        target,
        masses,
        scores,
    ):
        n = len(g)
        ix = np.arange(n)
        post = extra[ix, 1 + dead]
        step = extra - post[:, None]
        hp = after * current[:, :, 5] / 100
        diff = hp[:, :5].sum(1) - hp[:, 5:].sum(1)
        sign = np.where(actor < 5, 1.0, -1.0)
        health = np.c_[diff, sign * hp[ix, actor], sign * delta / 128]
        z = designs["update"][:, -16:-8]
        x = inputs["move"]
        # The first two flash features encode access and access times aim.
        strength = (0.1 + 0.9 * x[:, 0]) * (0.1 + 0.9 * z[:, 2]) * (0.5 + 0.5 * z[:, 0])
        desc = np.c_[strength, x[:, 1], x[:, 4:6].any(1), x[:, 10], x[:, [-6, -4, -3]]]

        def aggregate(mode, values=desc):
            result = np.zeros((n, desc.shape[1]))
            for side, sel in [(1, p < 5), (-1, p >= 5)]:
                idx = np.flatnonzero(sel)
                if mode == "best":
                    order = idx[np.argsort(-strength[idx], kind="stable")]
                    ids, ind = np.unique(row[order], return_index=True)
                    result[ids] += side * values[order[ind]]
                else:
                    wt = strength[idx] if mode == "contact" else np.ones(len(idx))
                    wt = wt / np.bincount(row[idx], wt, minlength=n)[row[idx]].clip(1e-9)
                    np.add.at(result, row[idx], side * wt[:, None] * values[idx])
            return result

        contact = aggregate("contact")
        designs2 = {
            "base": (np.empty((n, 0)), 30),
            "health": (health, 120),
            "best": (np.c_[health, aggregate("best")], 120),
            "uniform": (np.c_[health, aggregate("uniform")], 120),
            "contact": (np.c_[health, contact], 120),
            "weak": (np.c_[health, contact], 30),
            "strong": (np.c_[health, contact], 480),
            "lean": (np.c_[health, contact[:, :2]], 120),
        }
        if ablate is not None:
            args = (designs2, aggregate, desc, health, row, p, inputs["opponent"], after, hp)
            designs2 = ablate(*args, delta) if timed else ablate(*args)
        losses = {"site": scores["move"][:, 3:4]}
        predictions = {}
        for name, (fields, penalty) in designs2.items():
            observed = np.c_[context, post, fields]
            k = observed.shape[1]

            def regress(mat, width=fields.shape[1], stop=k, pen=penalty):
                penalties = np.full(mat.shape[1], 30.0)
                penalties[stop - width : stop] = pen
                return fit(mat, y * 0.998 + 0.001, ix, w, True, pen=gpu(penalties))[fold]

            direct = expit((observed * regress(observed)).sum(1))
            co = regress(np.c_[observed, step[ix, target]])
            cond = expit((observed * co[:, :k]).sum(1)[:, None] + np.einsum("npk,nk->np", step, co[:, k:]))
            path = (cond * masses["move"]).sum(1)
            fixed = (cond * masses["fire"]).sum(1)
            for tag, prob in [("Direct", direct), ("Path", path), ("Fixed", fixed)]:
                assert np.isfinite(prob).all() and ((prob >= 0) & (prob <= 1)).all()
                losses[name + tag] = ((prob - y) ** 2)[:, None]
                if audit is not None or nested is not None:
                    predictions[name + tag] = prob
        if audit is not None or nested is not None:
            predictions["site"] = masses["move_winner"]
        if audit is not None:
            audit(split, meta, g, eligible, delta, y, predictions)
        if nested is not None:
            nested(
                split,
                meta,
                g,
                eligible,
                delta,
                y,
                w,
                fold,
                context,
                extra,
                dead,
                target,
                designs2["plusHP"][0],
                masses,
                predictions,
            )
        tests = (
            [(k + "Path", k + t) for k in designs2 for t in ["Direct", "Fixed"]]
            + [(k + "Path", "site") for k in designs2]
            + [(reference + t, k + t) for t in ["Direct", "Path"] for k in designs2 if k != reference]
        )
        compare(rows, meta, g, eligible, 16, "pool", split, losses, tests, ["winner"])

    run(pool=pool, prefix=prefix)
    pd.DataFrame(rows).to_csv(OUT / f"{prefix}_matched.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
