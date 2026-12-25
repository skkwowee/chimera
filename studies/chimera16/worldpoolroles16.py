"""Decompose immediate reply contributions after an observed kill. Development only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from worldbroad16 import OUT
from worldpoolreason16 import main as run


def main():
    rows = []

    def roles(split, meta, g, eligible, net, tick, y, raw, cond, null, dead, masses, replace, predictions):
        _, _, _, _, second, late, _, row, role, lookup, q, _ = masses["reply_inputs"]
        quick, slow, _ = masses["timing"]
        p = masses["shooter"]
        repeat, trade, same = role.T
        groups = {"trade": trade, "repeat": repeat, "ally": same & ~repeat, "other": ~same & ~trade}
        np.testing.assert_array_equal(sum(x.astype(int) for x in groups.values()), 1)
        n = len(g)

        def total(z):
            return np.bincount(row, z, minlength=n)

        early = second & ~late
        peer = rotate(masses["live_hp"] > 0)
        index = np.full((n, 10, 10), -1)
        index[row, p, q] = np.arange(len(row))
        a = index[row, peer[row, p], q]
        b = index[row, p, peer[row, q]]
        for idx in [a, b]:
            np.testing.assert_array_equal(np.sort(idx), np.arange(len(row)))
            np.testing.assert_allclose(total(quick[idx] * (q < 5)), total(quick * (q < 5)), atol=1e-9)
        base = replace(slow)

        def distribute(mass, values):
            return values * total(mass)[row] / total(values)[row].clip(1e-15)

        controls = {"noEarly": base, "noLate": replace(quick), "direct": predictions["plusHPDirect"]}
        probs = {"swapShooter": quick[a], "swapTarget": quick[b], "lateIdentity": distribute(quick, slow)}
        # Redistribute within each victim side while preserving its mass.
        probs["lateWithinSide"] = sum(distribute(quick * m, slow * m) for m in [q < 5, q >= 5])
        for key, z in probs.items():
            np.testing.assert_allclose(total(z), total(quick), atol=1e-8)
            controls[key] = replace(slow + z)
        np.testing.assert_allclose(controls["swapShooter"], raw, atol=1e-8)
        for key, m in groups.items():
            controls[key] = replace(slow + quick * ~m)
        contributions = {k: (raw - controls[k]) * (2 * y - raw - base) for k in groups}
        np.testing.assert_allclose(sum(contributions.values()), (base - y) ** 2 - (raw - y) ** 2, atol=1e-8)
        full_loss = total((quick - early) ** 2) + (total(quick) - total(early)) ** 2
        for scope, mask in [("even", net == 0), ("one", abs(net) == 1), ("close", abs(net) <= 1), ("all", eligible)]:
            idx = np.flatnonzero(mask & eligible)
            seq = idx[np.argsort(tick[idx], kind="stable")]
            _, sel = np.unique(g[seq], return_index=True)
            k = seq[sel]
            _, series = np.unique(meta.series.to_numpy()[g[k]], return_inverse=True)
            size = series.max() + 1
            boot = np.random.default_rng(1636).multinomial(size, np.full(size, 1 / size), size=10000)
            den = boot @ np.bincount(series)

            def ci(x, k=k, series=series, den=den, boot=boot):
                return np.quantile((boot @ np.bincount(series, x[k])) / den, [0.025, 0.975])

            good = (raw[k] >= 0.5) == y[k]
            for key, alt in controls.items():
                cost = (alt - y) ** 2 - (raw - y) ** 2
                low, high = ci(cost)
                correct = (alt[k] >= 0.5) == y[k]
                summary = dict(
                    split=split,
                    scope=scope,
                    comparison=key,
                    rounds=len(k),
                    series=size,
                    hits=good.sum(),
                    rescues=(good & ~correct).sum(),
                    losses=(~good & correct).sum(),
                    cost=cost[k].mean(),
                    low=low,
                    high=high,
                )
                if key in groups:
                    mask0 = groups[key]
                    val = contributions[key]
                    lo, hi = ci(val)
                    summary.update(
                        observed=total(early & mask0)[k].sum(),
                        expected=total(quick * mask0)[k].sum(),
                        contribution=val[k].mean(),
                        contrib_low=lo,
                        contrib_high=hi,
                    )
                if key in probs:
                    loss = total((probs[key] - early) ** 2) + (total(quick) - total(early)) ** 2
                    lo, hi = ci(loss - full_loss)
                    summary.update(edge_cost=(loss - full_loss)[k].mean(), edge_low=lo, edge_high=hi)
                rows.append(summary)

    run(roles, "worldpoolroles16")
    pd.DataFrame(rows).to_csv(OUT / "worldpoolroles16_audit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
