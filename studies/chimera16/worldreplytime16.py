"""Competing early and delayed directed replies at observed kills. Development only."""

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
        eligible = mask & (delta <= 96)
        weights = w * (delta <= 96)
        left = np.log(np.maximum(97 - delta[row], 1) / 64)
        late = second & (delay[row] >= 0.5)
        early = second & ~late
        slow = (delay >= 0.5) & (trade > 0)
        losses = {}

        def total(x):
            return np.bincount(row, x, minlength=n)

        def rates(x, label, train, pen=32):
            beta = fit(x, label, h, train[:, clocks], True, pen=pen)[fold[row]]
            return np.exp((x * beta).sum(1))

        def assess(name, fast, slowp):
            allp = fast + slowp
            assert np.isfinite(allp).all() and (allp >= 0).all() and (total(allp) <= 1 + 1e-7).all()
            risk = total(slowp * role[:, 1])
            side = np.zeros(extra.shape[:2])
            side[ix, 1 + dead] = 1 - total(allp)
            np.add.at(side, (row, lookup[dead[row], q]), allp)
            win = forecast(extra, prob=side)
            null = (total(allp) - total(second)) ** 2
            loss = total((fast - early) ** 2 + (slowp - late) ** 2) + null
            losses[name] = np.c_[loss, total((allp - second) ** 2) + null, (risk - slow) ** 2, (win - y) ** 2]
            for cutoff in [0.05, 0.1, 0.2]:
                cand = np.flatnonzero(eligible & (risk >= cutoff))
                seq = cand[np.argsort(tick[cand], kind="stable")]
                _, ind = np.unique(g[seq], return_index=True)
                sel = seq[ind]
                good = sel[slow[sel]]
                calls.append(
                    dict(
                        split=split,
                        model=name,
                        threshold=cutoff,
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

        x = designs["update"]
        mat = np.c_[x, left]
        # Separate delayed forecast and a conditional early fit given no delayed event.
        z = rates(mat, late, weights)
        early_rate = rates(mat, early, weights * (1 - total(late)))
        assess("separate", early_rate / (1 + total(early_rate)[row]) / (1 + total(z)[row]), z / (1 + total(z)[row]))
        # Reverse the order to model immediate events before delayed replies.
        a = rates(mat, early, weights)
        b = rates(mat, late, weights * (1 - total(early)))
        assess("ordered", a / (1 + total(a)[row]), b / (1 + total(b)[row]) / (1 + total(a)[row]))
        # Fit the timing split only on actual reply edges. Predict timing on every possible edge.
        observed = np.flatnonzero(second)
        for name in ["update", "fixed", "peer", "one"]:
            x = designs[name]
            raw = rates(x, second, w)
            pred = raw / (1 + total(raw)[row])
            time = np.c_[np.ones(len(row)), left, role]
            if name != "fixed":
                time = np.c_[time, x[:, -16:]]

            def share(features, pen):
                beta = fit(
                    features[observed],
                    late[observed],
                    np.arange(len(observed)),
                    weights[:, row[observed]],
                    True,
                    pen=pen,
                )[fold[row]]
                return expit((features * beta).sum(1))

            frac = share(time, 32)
            assess(name, pred * (1 - frac), pred * frac)
            if name != "update":
                continue
            for key, feat, pen in [("clock", time[:, :2], 32), ("role", time[:, :5], 32), ("shrink", time, 128)]:
                frac = share(feat, pen)
                assess(key, pred * (1 - frac), pred * frac)
            # Both bins and the no-reply outcome share one softmax denominator.
            for key, feat in [("shared", time[:, :5]), ("joint", time)]:
                stacked = np.c_[
                    np.repeat(x, 2, axis=0), np.repeat(feat, 2, axis=0) * np.tile([-1.0, 1.0], len(row))[:, None]
                ]
                label = np.stack([early, late], 1).ravel()
                beta = fit(stacked, label, np.repeat(h, 2), weights[:, clocks], True, pen=32)[fold[row]]
                cut = x.shape[1]
                common = (x * beta[:, :cut]).sum(1)
                shift = (feat * beta[:, cut:]).sum(1)
                fast = np.exp(common - shift)
                slowp = np.exp(common + shift)
                denom = 1 + total(fast + slowp)[row]
                assess(key, fast / denom, slowp / denom)
        tests = (
            [(key, "separate") for key in losses if key != "separate"]
            + [("joint", "shared"), ("joint", "update")]
            + [("update", key) for key in ["clock", "role", "peer", "fixed", "one", "shrink"]]
        )
        compare(
            rows, meta, g, eligible, 16, "timing", split, losses, tests, ["timed_edge", "edge", "late_trade", "winner"]
        )
        print(split, eligible.sum(), slow[eligible].sum(), flush=True)

    run(study)
    pd.DataFrame(rows).to_csv(OUT / "worldreplytime16.csv", index=False, float_format="%.10f")
    pd.DataFrame(calls).to_csv(OUT / "worldreplytime16_calls.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
