"""Matched winner fits and half-second trade warnings at observed gun kills. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldbroad16 import OUT, compare, fit
from worldrefresh16 import main as run


def main():
    rows = []
    calls = []

    def study(
        split,
        meta,
        g,
        mask,
        w,
        fold,
        clocks,
        h,
        row,
        p,
        q,
        actor,
        dead,
        after,
        current,
        role,
        designs,
        second,
        lookup,
        tick,
        delta,
        delay,
        trade,
        y,
        context,
        extra,
        target,
        forecast,
    ):
        n = len(g)
        ix = np.arange(n)

        def total(x):
            return np.bincount(row, x, minlength=n)

        post = extra[ix, 1 + dead]
        base = np.c_[context, post, delta / 128]
        step = extra - post[:, None]
        scores = {}
        warnings = {}

        def predict(x):
            co = fit(x, second, h, w[:, clocks], True, pen=32)[fold[row]]
            rate = np.exp((x * co).sum(1))
            return rate / (1 + total(rate)[row])

        def outcome(x, prob=None):
            mat = x if prob is None else np.c_[x, step[ix, target]]
            beta = fit(mat, y * 0.998 + 0.001, ix, w, True, pen=30)[fold]
            k = x.shape[1]
            raw = (x * beta[:, :k]).sum(1)
            if prob is None:
                return expit(raw)
            return (prob * expit(raw[:, None] + np.einsum("npk,nk->np", step, beta[:, k:]))).sum(1)

        def record(key, pred):
            scores[key] = ((pred - y) ** 2)[:, None]

        record("base", outcome(base))

        def pool(x):
            # Directional survivor features, pooled by team and by the observed killer's role.
            z = x[:, -16:-8]
            fields = []
            for select in [p < 5, p >= 5, role[:, 0], role[:, 1]]:
                top = np.zeros((n, 4))
                np.maximum.at(top, row[select], z[select, :4])
                fields.append(top)
            hp = current[:, :, 5] / 100 * after
            return np.c_[base, hp[:, :5].sum(1), hp[:, 5:].sum(1), hp[ix, actor], np.concatenate(fields, 1)]

        eligible = mask & (delta <= 96)
        slow = (delay >= 0.5) & (trade > 0)
        assert (slow <= (delta <= 96)).all()
        for name in ["fixed", "prior", "one", "state", "peer", "update"]:
            x = designs[name]
            pred = predict(x)
            side = np.zeros(extra.shape[:2])
            side[ix, 1 + dead] = 1 - total(pred)
            np.add.at(side, (row, lookup[dead[row], q]), pred)
            np.testing.assert_allclose(side.sum(1), 1)
            record(name, forecast(extra, prob=side))
            if name in ["update", "peer", "state"]:
                z = pool(x)
                record(name + "_direct", outcome(z))
                record(name + "_path", outcome(z, side))
            if name == "update":
                record("base_path", outcome(base, side))
            # Train a separate competing-edge forecast. Early replies count as misses.
            late = second & (delay[row] >= 0.5)
            remaining = np.maximum(97 - delta, 1) / 64
            mat = np.c_[x, np.log(remaining[row])]
            weights = w * (delta <= 96)
            coef = fit(mat, late, h, weights[:, clocks], True, pen=32)[fold[row]]
            rate = np.exp((mat * coef).sum(1))
            delayed = total(rate * role[:, 1]) / (1 + total(rate))
            raw = total(pred * role[:, 1])
            for key, risk in [(name, delayed), (name + "_any", raw)]:
                warnings[key] = ((risk - slow) ** 2)[:, None]
                for limit in [0.1, 0.2]:
                    cand = np.flatnonzero(eligible & (risk >= limit))
                    seq = cand[np.argsort(tick[cand], kind="stable")]
                    _, ind = np.unique(g[seq], return_index=True)
                    sel = seq[ind]
                    good = sel[slow[sel]]
                    calls.append(
                        dict(
                            split=split,
                            model=key,
                            threshold=limit,
                            rounds=len(np.unique(g[eligible])),
                            calls=len(sel),
                            hits=len(good),
                            too_soon=int(trade[sel].sum()) - len(good),
                            errors=len(sel) - len(good),
                            expected=risk[sel].sum(),
                            median_s=np.median(delay[good]) if len(good) else np.nan,
                            one_s=(delay[good] >= 1).sum(),
                        )
                    )
        tests = (
            [("update", k) for k in ["fixed", "base", "update_direct", "update_path", "base_path"]]
            + [("update_path", k) for k in ["update_direct", "peer_path", "state_path", "base_path"]]
            + [("update_direct", "base"), ("base_path", "base")]
        )
        compare(rows, meta, g, mask, 16, "conditional", split, scores, tests, ["winner"])
        compare(
            rows,
            meta,
            g,
            eligible,
            16,
            "lead",
            split,
            warnings,
            [("update", k) for k in ["fixed", "prior", "one", "state", "peer", "update_any"]],
            ["late_trade"],
        )
        print(split, eligible.sum(), slow[eligible].sum(), flush=True)

    run(study)
    pd.DataFrame(rows).to_csv(OUT / "worldreplydirect16.csv", index=False, float_format="%.10f")
    pd.DataFrame(calls).to_csv(OUT / "worldreplydirect16_calls.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
