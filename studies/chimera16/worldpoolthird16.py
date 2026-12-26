"""Forecast whether the reply shooter becomes the next gun casualty. Development only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from scipy.special import expit
from worldbroad16 import OUT, compare, core, development, fit
from worldpoolclock16 import main as run


def labels(t, delta, row, p, q, second):
    d = development()[0]
    ids = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[t["r"]]
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    result = np.zeros(len(p), bool)
    lead = np.zeros(len(row))
    for j in np.flatnonzero(second):
        k = row[j]
        lo, hi = np.searchsorted(log[:, 0], [ids[k], ids[k] + 1])
        _, stamp, a, b, gun, kind, _ = log[lo:hi].T
        dt = stamp - t["tick"][k]
        legal = (a >= 0) & (b >= 0) & (a // 5 != b // 5) & (kind == 1) & (gun == 1) & (dt > delta[k])
        first = dt[legal].min()
        reply = np.flatnonzero(legal & (dt == first))
        assert len(reply) == 1 and first <= 128 and a[reply[0]] == p[j] and b[reply[0]] == q[j]
        nxt = legal & (dt > first) & (dt <= first + 128)
        if nxt.any():
            tick = dt[nxt].min()
            sel = np.flatnonzero(nxt & (dt == tick))
            result[j] = len(sel) == 1 and b[sel[0]] == p[j]
            lead[j] = (tick - delta[k]) / 64
    return result, lead


def main(extension=None, prefix="worldpoolthird16", transfer=None, use_prior=False):
    rows = []
    calls = []
    t = core()

    def nested(split, meta, g, eligible, delta, y, w, fold, context, extra, dead, target, fields, masses, predictions):
        x, z, _, _, second, late, _, row, role, lookup, q, _ = masses["reply_inputs"]
        quick, slow, _ = masses["timing"]
        p = masses["shooter"]
        n = len(g)
        ix = np.arange(n)

        def total(v):
            return np.bincount(row, v, minlength=n)

        actual, seconds = labels(t, delta, row, p, q, second)
        hp = masses["live_hp"]
        alive = hp > 0
        idx = np.full((n, 10, 10), -1)
        idx[row, p, q] = np.arange(len(row))
        swap = idx[row, rotate(alive)[row, p], q]
        np.testing.assert_array_equal(np.sort(swap), np.arange(len(row)))
        count = alive.reshape(n, 2, 5).sum(2)
        remaining = count[row, q // 5] - 1
        possible = remaining > 0
        assert not actual[~possible].any()
        group = 10 * row + p

        def others(v):
            return np.bincount(group, v)[group] - v

        reach = np.c_[others(x[:, -16]), others(z[:, 2]), others(z[:, 3]), others(z[:, 1])]
        fire = np.c_[others(z[idx[row, q, p], 10]), others(z[idx[row, q, p], 4:6].any(1))]
        state = np.c_[hp[row, p] / 100, x[:, -9], z[:, 10], z[:, -6]]
        base = np.c_[np.ones(len(row)), remaining, count[row, p // 5], role]
        detail = np.c_[state, reach, fire]
        observed = np.flatnonzero(second & possible)

        def predict(feat, include_time=True, label=actual, train=observed):
            mat = np.c_[feat, late] if include_time else feat
            co = fit(mat[train], label[train], np.arange(len(train)), w[:, row[train]], True, pen=30)[fold[row]]
            a = (feat * co[:, : feat.shape[1]]).sum(1)
            b = a + co[:, -1] if include_time else a
            return expit(a) * possible, expit(b) * possible

        # A signed extra casualty in the winner fit. No future state as an input at inference.
        sign = np.where(p < 5, -1.0, 1.0)
        post = extra[ix, dead + 1]
        change = extra - post[:, None]
        design = np.c_[context, post, fields]
        mat = np.c_[design, change[ix, target], total(actual * sign)]
        beta = fit(mat, y * 0.998 + 0.001, ix, w, True, pen=30)[fold]
        k = design.shape[1]
        null = (design * beta[:, :k]).sum(1)
        edge = null[row] + (change[row, lookup[dead[row], q]] * beta[row, k:-1]).sum(1)
        prior = expit(null) + total((quick + slow) * (expit(edge) - expit(null[row])))
        shift = expit(edge + sign * beta[row, -1]) - expit(edge)
        truth = total(actual)
        lead = total(actual * seconds)
        scores = {}
        conditional = {}
        winner = {
            "path": ((predictions["plusHPPath"] - y) ** 2)[:, None],
            "direct": ((predictions["plusHPDirect"] - y) ** 2)[:, None],
        }

        def assess(name, a, b):
            joint = quick * a + slow * b
            risk = total(joint)
            assert (risk <= total(quick + slow) + 1e-8).all()
            win = prior + total(joint * shift)
            assert ((win >= 0) & (win <= 1)).all()
            winner[name] = ((win - y) ** 2)[:, None]
            conditional[name] = (total(np.where(late, b, a) * second) - truth)[:, None] ** 2
            scores[name] = np.c_[(risk - truth) ** 2, total((joint - actual) ** 2) + (risk - truth) ** 2]
            seq = np.flatnonzero(eligible)
            seq = seq[np.argsort((t["tick"] + delta)[seq], kind="stable")]
            peaks = pd.Series(risk[seq]).groupby(g[seq]).max().sort_values(ascending=False).to_numpy()
            for frac in [0.05, 0.1]:
                budget = round(len(peaks) * frac)
                sel = seq[risk[seq] >= peaks[budget - 1]]
                _, take = np.unique(g[sel], return_index=True)
                use = sel[take]
                assert len(use) == budget
                ok = use[truth[use] > 0]
                calls.append(
                    dict(
                        split=split,
                        model=name,
                        coverage=frac,
                        rounds=len(peaks),
                        calls=budget,
                        hits=len(ok),
                        errors=budget - len(ok),
                        expected=risk[use].sum(),
                        median_s=np.median(lead[ok]) if len(ok) else np.nan,
                        one_s=(lead[ok] >= 1).sum(),
                        events=truth[eligible].sum(),
                    )
                )

        full = predict(np.c_[base, detail])
        assess("full", *full)
        assess("base", *predict(base))
        assess("state", *predict(np.c_[base, state]))
        assess("reach", *predict(np.c_[base, state, reach]))
        assess("wrong", *predict(np.c_[base, detail[swap]]))
        assess("swap", full[0][swap], full[1][swap])
        assess("untimed", *predict(np.c_[base, detail], False))
        tests = [("full", key) for key in scores if key != "full"]
        if extension is not None:
            tests = extension(
                split,
                meta,
                g,
                eligible,
                t,
                delta,
                row,
                p,
                q,
                alive,
                second,
                late,
                possible,
                actual,
                quick,
                slow,
                base,
                detail,
                swap,
                predict,
                assess,
                total,
            )
        if transfer is not None:
            tests = transfer(
                split,
                meta,
                g,
                eligible,
                t,
                delta,
                row,
                p,
                q,
                alive,
                second,
                late,
                possible,
                actual,
                quick,
                slow,
                base,
                detail,
                swap,
                assess,
                total,
                x,
                z,
                role,
                dead,
                w,
                fold,
                others,
                idx,
                **({"prior_pose": masses["prior_pose"]} if use_prior else {}),
            )
        compare(rows, meta, g, eligible, 16, "joint", split, scores, tests, ["return", "pair_return"])
        compare(
            rows,
            meta,
            g,
            eligible & (total(second & possible) > 0),
            16,
            "observed",
            split,
            conditional,
            tests,
            ["return"],
        )
        compare(
            rows,
            meta,
            g,
            eligible,
            16,
            "round",
            split,
            winner,
            tests + [("full", "path"), ("full", "direct")],
            ["winner"],
        )
        print(split, eligible.sum(), second[eligible[row]].sum(), truth[eligible].sum(), flush=True)

    run(prefix=prefix, nested=nested)
    for data, key in [(rows, "scores"), (calls, "calls")]:
        pd.DataFrame(data).to_csv(OUT / f"{prefix}_{key}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
