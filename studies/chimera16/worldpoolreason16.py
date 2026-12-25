"""Which inputs change the favorite on equal counts? Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldbroad16 import OUT, core, fit
from worldpoolclock16 import main as run


def main(roles=None, prefix="worldpoolreason16"):
    rows = []
    tick = core()["tick"]

    def nested(split, meta, g, eligible, delta, y, w, fold, context, extra, dead, target, fields, masses, predictions):
        ix = np.arange(len(g))

        def co(x):
            return fit(x, y * 0.998 + 0.001, ix, w, True, pen=30)[fold]

        hp = masses["live_hp"].reshape(len(g), 2, 5)
        counts = (hp > 0).sum(2)
        net = counts[:, 0] - counts[:, 1]
        total_hp = hp.sum(2) / 100
        x = np.c_[
            np.ones(len(g)),
            counts,
            net / np.sqrt(counts.sum(1).clip(1)),
            counts == 1,
            total_hp,
            total_hp / counts.clip(1),
        ]
        health = expit((x * co(x)).sum(1))
        assert fields.shape[1] == 17 and extra.shape[2] == 13

        def refit(f, changes):
            post = changes[ix, dead + 1]
            step = changes - post[:, None]
            mat = np.c_[context, post, f]
            beta = co(np.c_[mat, step[ix, target]])
            k = mat.shape[1]
            return expit((mat * beta[:, :k]).sum(1)[:, None] + np.einsum("npk,nk->np", step, beta[:, k:]))

        cond = refit(fields, extra)
        raw = predictions["plusHPPath"]

        def marginal(a):
            return (a * masses["move"]).sum(1)

        np.testing.assert_allclose(marginal(cond), raw, atol=1e-7)
        _, _, _, _, _, _, _, row, role, lookup, q, _ = masses["reply_inputs"]
        quick, slow, untimed = masses["timing"]
        null = cond[ix, dead + 1]

        def replace(prob):
            shift = cond[row, lookup[dead[row], q]] - null[row]
            return null + np.bincount(row, prob * shift, minlength=len(g))

        np.testing.assert_allclose(replace(quick + slow), raw, atol=1e-7)
        if roles is not None:
            return roles(
                split, meta, g, eligible, net, tick + delta, y, raw, cond, null, dead, masses, replace, predictions
            )
        models = {
            "health": health,
            "direct": predictions["plusHPDirect"],
            "site": predictions["site"],
            "noSite": marginal(refit(fields, extra[:, :, :3])),
            "noReply": null,
            "noEarly": replace(slow),
            "noLate": replace(quick),
            "noTrade": replace((quick + slow) * ~role[:, 1]),
            "untimed": replace(untimed),
            "noReplyMove": predictions["plusHPFixed"],
            "noHPAmount": predictions["damagePath"],
        }
        for name, cols in [
            ("noDamage", [5, 12, 13, 14, 15, 16]),
            ("noMotion", [7, 8, 9]),
            ("noContact", [3, 4]),
            ("noHealth", [0, 1, 2]),
        ]:
            models[name] = marginal(refit(np.delete(fields, cols, axis=1), extra))
        for scope, mask in [("even", net == 0), ("close", abs(net) <= 1)]:
            idx = np.flatnonzero(eligible & mask)
            seq = idx[np.argsort((tick + delta)[idx], kind="stable")]
            for rule in ["first", "flip"]:
                cand = seq if rule == "first" else seq[(raw[seq] >= 0.5) != (health[seq] >= 0.5)]
                _, take = np.unique(g[cand], return_index=True)
                a = cand[take]
                _, series = np.unique(meta.series.to_numpy()[g[a]], return_inverse=True)
                m = series.max() + 1
                boot = np.random.default_rng(1635).multinomial(m, np.full(m, 1 / m), size=10000)
                den = boot @ np.bincount(series)
                full = raw[a]
                good = (full >= 0.5) == y[a]
                for name, prob in models.items():
                    alt = prob[a]
                    correct = (alt >= 0.5) == y[a]
                    err = (alt - y[a]) ** 2 - (full - y[a]) ** 2
                    low, high = np.quantile((boot @ np.bincount(series, err)) / den, [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            rule=rule,
                            model=name,
                            calls=len(a),
                            series=m,
                            hits=good.sum(),
                            alternative=correct.sum(),
                            changed=(correct != good).sum(),
                            rescues=(good & ~correct).sum(),
                            losses=(~good & correct).sum(),
                            mean_abs=np.abs(full - alt).mean(),
                            brier=((full - y[a]) ** 2).mean(),
                            cost=err.mean(),
                            low=low,
                            high=high,
                        )
                    )

    run(prefix=prefix, nested=nested)
    if roles is not None:
        return
    pd.DataFrame(rows).to_csv(OUT / "worldpoolreason16_audit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
