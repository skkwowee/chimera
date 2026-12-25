"""Choose blocked opponents for a replay call with at least 32 ticks of lead."""

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from worldblockcal16 import main as run
from worldblocklead16 import logistic
from worldbroad16 import OUT, compare, fit


def main():
    rows = []
    calls = []

    def candidates(
        split,
        meta,
        g,
        mask,
        fold,
        lead,
        tick,
        mat,
        tr,
        score,
        correct,
        top_train,
        conf,
        hit,
        top_index,
        pred,
        row,
        truth,
        w,
        clocks,
        h,
    ):
        n = len(g)

        def features(index, prob):
            x = mat[index]
            z = logit(prob.clip(1e-5, 1 - 1e-5))
            return np.concatenate([np.stack([np.ones_like(z), z], -1), x[..., -12:], x[..., [2, 3, 11]]], -1)

        x = features(top_train, score)
        test = features(top_index, conf)

        def calibrate(y, m):
            beta = logistic(x, y, m)[fold]
            return expit((test * beta).sum(1))

        joint = calibrate(correct, tr) * calibrate(correct * (lead >= 32), tr & (correct > 0))
        slow = truth & (lead[row] >= 32)
        obs = np.flatnonzero(truth)

        def timing(z):
            co = fit(z[obs], slow[obs], np.arange(len(obs)), w[:, row[obs]], True, pen=24)
            return expit((z * co[fold[row]]).sum(1))

        def total(z):
            return np.bincount(row, z, minlength=n)

        def race(labels):
            beta = np.vstack([fit(mat, labels, h, w[k : k + 5, clocks], True, pen=32) for k in range(0, len(w), 5)])
            z = np.exp((mat * beta[fold[row]]).sum(1))
            return z / (1 + total(z)[row])

        base = pred * timing(mat)
        short = pred * timing(np.c_[mat[:, 0], mat[:, [2, 3, 11]], mat[:, -12:]])
        fixed = pred * timing(mat[:, :-12])
        direct = race(slow)

        def top(prob):
            best = np.zeros(n)
            np.maximum.at(best, row, prob)
            idx = np.full(n, len(row), int)
            np.minimum.at(idx, row, np.where(prob == best[row], np.arange(len(row)), len(row)))
            assert (idx[mask] < len(row)).all()
            return best, idx.clip(max=len(row) - 1)

        models = {
            "joint": (joint, top_index),
            "locked": (base[top_index], top_index),
            "all": top(base),
            "short": top(short),
            "fixed": top(fixed),
            "direct": top(direct),
            "blend": top((base + direct) / 2),
        }
        tests = [(k, "joint") for k in models if k != "joint"] + [
            ("all", k) for k in ["locked", "short", "fixed", "direct", "blend"]
        ]
        scores = {}
        for key, z in [
            ("all", base),
            ("short", short),
            ("fixed", fixed),
            ("direct", direct),
            ("blend", (base + direct) / 2),
        ]:
            assert (total(z) <= 1 + 1e-7).all()
            scores[key] = (total((z - slow) ** 2) + (total(z) - total(slow)) ** 2)[:, None]
        compare(
            rows,
            meta,
            g,
            mask,
            16,
            "all_pairs",
            split,
            scores,
            [("all", k) for k in scores if k != "all"],
            ["late_pair"],
        )
        for fraction in [0.05, 0.1, 0.2]:
            loss = {}
            for name, (p, idx) in models.items():
                peaks = pd.Series(p[mask]).groupby(g[mask]).max().sort_values(ascending=False).to_numpy()
                budget = round(len(peaks) * fraction)
                threshold = peaks[budget - 1]
                cand = np.flatnonzero(mask & (p >= threshold))
                seq = cand[np.argsort(tick[cand], kind="stable")]
                _, j = np.unique(g[seq], return_index=True)
                a = seq[j]
                assert len(a) == budget
                ok = a[slow[idx[a]]]
                changed = a[idx[a] != top_index[a]]
                seconds = lead[ok] / 64
                calls.append(
                    dict(
                        split=split,
                        model=name,
                        coverage=fraction,
                        threshold=threshold,
                        rounds=len(peaks),
                        calls=len(a),
                        hits=len(ok),
                        errors=len(a) - len(ok),
                        expected=p[a].sum(),
                        too_soon=truth[idx[a]].sum() - len(ok),
                        median_s=np.median(seconds) if len(ok) else np.nan,
                        one_s=(seconds >= 1).sum(),
                        changed=len(changed),
                        rescued=slow[idx[changed]].sum(),
                        lost=slow[top_index[changed]].sum(),
                    )
                )
                success = np.zeros(n)
                success[ok] = 1
                loss[name] = (-success * np.bincount(g[mask], minlength=len(meta))[g])[:, None]
            compare(
                rows, meta, g, mask, 16, f"top{int(100 * fraction)}", split, loss, tests, ["negative_hits_per_round"]
            )
        print(split, flush=True)

    run(candidates=candidates)
    pd.DataFrame(rows).to_csv(OUT / "worldblockrank16.csv", index=False, float_format="%.10f")
    pd.DataFrame(calls).to_csv(OUT / "worldblockrank16_calls.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
