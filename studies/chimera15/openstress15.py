"""Stress-test the opening-distance adjustment against sample size and clock controls."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from densemarks15 import views
from markshift15 import update
from openingaudit15 import variants
from quietgate15 import gate
from repeatimpact15 import references
from sklearn.linear_model import LogisticRegression
from stackmark15 import inputs
from swing15 import DEST, partition, round_weights, weights

STRENGTHS = (0.25 * np.sqrt(12), 1.25, 2.0, 4.0, 8.0)


def corrections(d, state, extra, usable, t, n, kind):
    out = {}
    seen = np.zeros(n, int)
    rng = np.random.default_rng(1515)
    for fold in range(8):
        tr, te = partition(d, fold)
        pool = tr[usable[tr] & (t[tr] >= 0)]
        for name in sorted(d.iloc[te]["map"].unique()):
            same = d["map"].eq(name).to_numpy()
            test = te[usable[te] & same[te]]
            if not len(test):
                continue
            train = pool[~same[pool]]
            seen[test] += 1
            if kind == "teams":
                train = pool
            draws = [rng.choice(pool, len(train), replace=False) for _ in range(8)] if kind == "matched" else [train]
            for ix in draws:
                w = round_weights(d.iloc[ix])

                def scale(x, ix=ix, test=test):
                    return ((x[np.r_[ix, test]] - x[ix].mean(0)) / x[ix].std(0).clip(min=1e-4)).clip(-6, 6)

                c = scale(state)
                a = scale(extra)

                def fit(v, ix=ix, w=w):
                    return LogisticRegression(C=0.005, max_iter=400).fit(
                        v[: len(ix)], t[ix], sample_weight=w / w.mean()
                    )

                base = fit(c).decision_function(c[len(ix) :])
                for k, s in enumerate(STRENGTHS if kind != "matched" else STRENGTHS[:1]):
                    v = np.c_[c, s * a]
                    model = fit(v)
                    shift = model.decision_function(v[len(ix) :]) - base
                    key = f"scale{k}"
                    out.setdefault(key, np.zeros(n))[test] += shift / len(draws)
                    if k in (0, 2) and kind != "matched":
                        # Freeze only the added columns at the training mean for the matching clock second.
                        frozen = v[len(ix) :].copy()
                        clock = d.seconds.to_numpy()
                        for second in np.unique(clock[test]):
                            choose = clock[ix] == second
                            frozen[clock[test] == second, -4:] = s * a[: len(ix)][choose].mean(0) if choose.any() else 0
                        placebo = model.decision_function(frozen) - base
                        out.setdefault(f"clock{k}", np.zeros(n))[test] = placebo
                        out.setdefault(f"residual{k}", np.zeros(n))[test] = shift - placebo
    np.testing.assert_array_equal(seen, usable[:n])
    return out


def main():
    d, h, y, dev, m, x = inputs()
    n = len(dev)
    ref = references(d, h, y, dev, m, x)
    count, z = variants(d, h)
    state = np.c_[x, count, views(np.load(DEST / "dense_local.npy", mmap_mode="r"))["recent"]]
    t = np.where(y < 3, y != 1, -1)
    truth = np.eye(5)[y[:n]]
    w = weights(dev)
    quiet = gate(h[:n], np.load(DEST / "observed_local.npy", mmap_mode="r")[:n])
    rows = []
    previous = pd.read_csv(DEST / "openrank.csv")
    for split in ("teams", "maps", "matched"):
        scores = corrections(d, state, z["mean"][:, :4], count > 0, t, n, split)
        for block, q in ref.items():
            old = ((q - truth) ** 2).sum(1)
            for key, delta in scores.items():
                p = update(q, delta, "change")
                new = ((p - truth) ** 2).sum(1)
                if key == "scale0" and split != "matched":
                    check = previous.query("control=='scaled' and split==@split and block==@block")
                    np.testing.assert_allclose(w @ new, check.reference.item(), atol=1e-8)
                diff = old - new
                by = pd.Series(w * diff).groupby(dev["map"].to_numpy()).sum()
                ll = np.log((p[np.arange(n), y[:n]] + 1e-10) / (q[np.arange(n), y[:n]] + 1e-10))
                rows.append(
                    dict(
                        split=split,
                        block=block,
                        recipe=key,
                        strength=STRENGTHS[int(key[-1])],
                        reference=w @ old,
                        brier=w @ new,
                        quiet=w @ (quiet * diff),
                        log_gain=w @ ll,
                        maps=(by > 0).sum(),
                        **interval(dev, w, diff),
                    )
                )
        print(split, flush=True)
    table = pd.DataFrame(rows)
    print(table.round(7).to_string(index=False))
    table.to_csv(DEST / "openstress.csv", index=False)


if __name__ == "__main__":
    main()
