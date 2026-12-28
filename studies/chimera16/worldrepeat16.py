"""Trade versus consecutive gun kill at a matched +32 landmark. Development only."""

import numpy as np
import pandas as pd
from worldteamtrade16 import OUT, joint, main


def targets(frame, k, stop, g, a, truth):
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    n = len(frame)
    target = np.full(n, 20)
    for r in np.flatnonzero(stop <= 64):
        idx = frame.trigger_row.iloc[r]
        lo, hi = np.searchsorted(log[:, 0], [idx, idx + 1])
        _, tick, src, dst, gun, kind, _ = log[lo:hi].T
        t = frame.trigger_tick.iloc[r] + stop[r]
        hits = np.flatnonzero((kind == 1) & (tick == t))
        if len(hits) != 1 or t >= frame.trigger_plant.iloc[r]:
            continue
        q = hits.item()
        s, v = src[q], dst[q]
        if gun[q] != 1 or min(s, v) < 0 or max(s, v) >= 10 or s // 5 == v // 5:
            continue
        if v == k[r]:
            target[r] = s
        elif s == k[r]:
            target[r] = 10 + v
    np.testing.assert_array_equal(np.minimum(target, 10), truth)
    assert (target < 10).sum() == 302
    valid = np.zeros((n, 10), bool)
    valid[g, a] = True
    assert valid[target < 20, target[target < 20] % 10].all()
    return target


def evaluate(frame, k, stop, g, a, truth, models):
    target = targets(frame, k, stop, g, a, truth)
    n = len(frame)
    second = np.where((target >= 10) & (target < 20), target - 10, 10)
    series = frame.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    counts = np.bincount(ids)
    sample = np.random.default_rng(16).integers(len(counts), size=(3000, len(counts)))
    rows = []
    for split, fold in [("series", ids % 5), ("maps", np.unique(frame["map"].to_numpy(), return_inverse=True)[1])]:
        separate = [joint(models["support"], g, a, t, series, fold)[:, :10] for t in (truth, second)]
        print(split, "incompatible", int(((separate[0] + separate[1]).sum(1) > 1).sum()), flush=True)
        bank = {"separate": np.column_stack(separate)}
        for name in ["support", "geometry", "swap"]:
            bank[name] = joint(models[name], g, a, target, series, fold, competing=True)[:, :20]
        for direction, t, opposite, offset in [("trade", truth, second, 0), ("repeat", second, truth, 10)]:
            y = t < 10
            assert not (y & (opposite < 10)).any()
            for name, v in bank.items():
                p = v[:, offset : offset + 10]
                prob = p.sum(1)
                exact = p.argmax(1) == t
                ref = "separate" if name in ("support", "separate") else "support"
                err = (prob - y) ** 2
                diff = err - (bank[ref][:, offset : offset + 10].sum(1) - y) ** 2
                totals = np.bincount(ids, weights=diff)
                lo, hi = np.quantile(totals[sample].sum(1) / counts[sample].sum(1), [0.025, 0.975])
                for cutoff in [0.1, 0.25, 0.5]:
                    call = prob >= cutoff
                    rows.append(
                        dict(
                            split=split,
                            direction=direction,
                            model=name,
                            ref=ref,
                            n=n,
                            events=y.sum(),
                            expected=prob.sum(),
                            brier=err.mean(),
                            delta=diff.mean(),
                            low=lo,
                            high=hi,
                            cutoff=cutoff,
                            calls=call.sum(),
                            expected_calls=prob[call].sum(),
                            false=(call & ~y).sum(),
                            opposite=(call & (opposite < 10)).sum(),
                            named=(call & exact).sum(),
                            quarter=(call & exact & (stop >= 48)).sum(),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "worldrepeat16_scores.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main(extension=evaluate)
