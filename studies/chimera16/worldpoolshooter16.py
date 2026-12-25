"""Does preserving the predicted reply shooter improve the winner fit? Development only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from scipy.special import expit
from worldbroad16 import OUT, compare, core, fit
from worldpoolclock16 import main as run


def main():
    rows = []
    changes = []
    clock = core()["tick"]

    def nested(split, meta, g, eligible, delta, y, w, fold, context, extra, dead, target, fields, masses, predictions):
        update, z, _, _, second, late, _, row, role, lookup, q, _ = masses["reply_inputs"]
        quick, slow, _ = masses["timing"]
        p = masses["shooter"]
        n = len(g)
        ix = np.arange(n)

        def total(x):
            return np.bincount(row, x, minlength=n)

        hp = masses["live_hp"]
        alive = hp > 0
        net = alive[:, :5].sum(1) - alive[:, 5:].sum(1)
        index = np.full((n, 10, 10), -1)
        index[row, p, q] = np.arange(len(row))
        swap = index[row, rotate(alive)[row, p], q]
        np.testing.assert_array_equal(np.sort(swap), np.arange(len(row)))
        group = row * 10 + q

        def pool(v):
            return np.bincount(group, v)[group]

        for a in (quick, slow):
            np.testing.assert_allclose(pool(a), pool(a[swap]), atol=1e-9)
        sign = np.where(p < 5, 1.0, -1.0)
        other = row * 10 + p

        def remaining(v):
            return np.bincount(other, v)[other] - v

        # Which other surviving opponents can threaten this shooter?
        danger = np.c_[remaining(z[:, 2]), remaining(z[:, 3]), remaining(z[:, 1])]
        state = np.c_[hp[row, p] / 100, role[:, 0], update[:, -9], z[:, 10], z[:, -6]]
        duel = np.c_[z[:, 1], z[:, 3], z[:, 4:6].any(1), update[:, -16]]

        def centered(v):
            result = v - np.column_stack([pool(x) for x in v.T]) / pool(np.ones(len(row)))[:, None]
            return result * sign[:, None]

        full = centered(np.c_[state, duel, danger])
        post = extra[ix, dead + 1]
        base = np.c_[context, post, fields]
        change = extra - post[:, None]
        cas = lookup[dead[row], q]
        np.testing.assert_array_equal(target[row[second]], cas[second])
        models = {"direct": predictions["plusHPDirect"], "base": predictions["plusHPPath"]}

        def estimate(name, x, timed=False):
            f = np.c_[x, np.zeros_like(x)] if timed else x
            l = np.c_[np.zeros_like(x), x] if timed else x
            tags = np.zeros((n, f.shape[1]))
            tags[row[second]] = np.where(late[second, None], l[second], f[second])
            design = np.c_[base, change[ix, target], tags]
            co = fit(design, y * 0.998 + 0.001, ix, w, True, pen=30)[fold]
            k = base.shape[1]
            h = k + change.shape[2]
            null = (base * co[:, :k]).sum(1)
            edge = null[row] + (change[row, cas] * co[row, k:h]).sum(1)

            def forecast(a, b):
                prob = expit(null)
                for mass, feat in [(a, f), (b, l)]:
                    alt = expit(edge + (feat * co[row, h:]).sum(1))
                    prob = prob + total(mass * (alt - expit(null[row])))
                assert ((prob >= 0) & (prob <= 1)).all()
                return prob

            models[name] = forecast(quick, slow)
            models[name + "Swap"] = forecast(quick[swap], slow[swap])
            if name == "full":
                models["uniform"] = forecast(
                    pool(quick) / pool(np.ones(len(row))), pool(slow) / pool(np.ones(len(row)))
                )

        estimate("check", np.zeros((len(row), 0)))
        np.testing.assert_allclose(models.pop("check"), models["base"], atol=1e-7)
        np.testing.assert_allclose(models.pop("checkSwap"), models["base"], atol=1e-7)
        estimate("state", centered(state))
        estimate("role", centered(role[:, [0]].astype(float)))
        estimate("danger", centered(danger))
        estimate("duel", centered(duel))
        estimate("full", full)
        estimate("timed", full, True)
        estimate("wrong", full[swap])
        tests = [(k, r) for k in ["state", "role", "danger", "duel", "full", "timed"] for r in ["base", k + "Swap"]] + [
            ("full", r) for r in ["direct", "uniform", "wrong", "timed"]
        ]
        loss = {k: ((v - y) ** 2)[:, None] for k, v in models.items()}
        for scope, mask in [("all", eligible), ("even", eligible & (net == 0)), ("close", eligible & (abs(net) <= 1))]:
            ids = np.flatnonzero(mask)
            seq = ids[np.argsort((clock + delta)[ids], kind="stable")]
            _, take = np.unique(g[seq], return_index=True)
            sel = seq[take]
            use = np.zeros(n, bool)
            use[sel] = True
            compare(rows, meta, g, use, 16, scope, split, loss, tests, ["winner"])
            for key, ref in tests:
                a, b = models[key][sel], models[ref][sel]
                correct = (a >= 0.5) == y[sel]
                prior = (b >= 0.5) == y[sel]
                changes.append(
                    dict(
                        split=split,
                        scope=scope,
                        design=key + "_vs_" + ref,
                        rounds=len(sel),
                        mean_abs=np.abs(a - b).mean(),
                        hits=correct.sum(),
                        reference=prior.sum(),
                        rescued=(correct & ~prior).sum(),
                        lost=(~correct & prior).sum(),
                    )
                )

    run(prefix="worldpoolshooter16", nested=nested)
    for data, tag in [(rows, "scores"), (changes, "changes")]:
        pd.DataFrame(data).to_csv(OUT / f"worldpoolshooter16_{tag}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
