"""Winner heads with pooled live-pair inputs and two-second duel forecasts. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldbroad16 import OUT, compare, fit, folds, load_forecasts, panel


def main():
    d, meta, r, g, u, s, _, _, keep, nine, _, x, _, ctx, _, label, _, _ = panel()
    n = len(g)
    idx = np.arange(n)
    assert (np.diff(u) >= 0).all()
    sign = np.where(s < 5, 1.0, -1.0)
    hit = label[:, 0]
    y = d.win.to_numpy()[r]

    def group(p):
        return np.bincount(u, p, minlength=n)

    actual = group(hit * sign)
    parts = [ctx]
    for side in (-1, 1):
        a = sign == side
        key = u[a]
        count = np.bincount(key, minlength=n)
        assert count.min() > 0
        val = x[a, 1:]
        avg = np.zeros((n, val.shape[1]))
        peak = np.full_like(avg, -np.inf)
        np.add.at(avg, key, val)
        np.maximum.at(peak, key, val)
        parts.extend([avg / count[:, None], peak])
    pooled = np.column_stack(parts)
    assert np.isfinite(pooled).all()
    rows = []
    for split in ("teams", "maps", "strict"):
        use, blocks = folds(d, r, len(load_forecasts()[0]), split)
        tr, te = map(np.stack, zip(*blocks, strict=True))
        np.testing.assert_array_equal(te.sum(0), use)
        assert not (tr & te).any()
        use = use & keep
        fold = te.argmax(0)
        w = (tr & keep) / np.bincount(g[keep], minlength=len(meta))[g].clip(min=1)
        p = np.zeros(len(u))
        for start in range(0, len(tr), 5):
            block = slice(start, start + 5)
            co = fit(x, hit, u, w[block], True, pen=32)
            for coef, mask in zip(co, te[block], strict=True):
                a = mask[u]
                rate = np.exp(x[a] @ coef)
                p[a] = rate / (1 + np.bincount(u[a], rate, minlength=n)[u[a]])
        mass = group(p)
        diff = group(p * sign)
        assert mass.max() <= 1
        preds = {}
        for name, base, reg in [("state", ctx, 30), ("pool", pooled, 30), ("shrunk", pooled, 200)]:

            def score(features, reg=reg, w=w, fold=fold):
                return np.vstack(
                    [fit(features, y * 0.998 + 0.001, idx, w[i : i + 8], True, pen=reg) for i in range(0, len(w), 8)]
                )[fold]

            preds[name] = expit((base * score(base)).sum(1))
            b = score(np.c_[base, actual])
            raw = (base * b[:, :-1]).sum(1)
            up, down = expit(raw + b[:, -1]), expit(raw - b[:, -1])
            flat = (1 - mass) * expit(raw) + mass * 0.5 * (up + down)
            preds[name + "_equal"] = flat
            preds[name + "_race"] = flat + diff * 0.5 * (up - down)
        tests = [(k + "_race", k + suffix) for k in ["state", "pool", "shrunk"] for suffix in ["", "_equal"]]
        tests.extend([("state_race", "pool"), ("state_race", "shrunk"), ("shrunk", "state")])
        losses = {k: ((v - y) ** 2)[:, None] for k, v in preds.items()}
        for name, mask in [("all", use), ("nine", use & nine)]:
            compare(rows, meta, g, mask, 128, name, split, losses, tests, ["win"])
        frame = pd.DataFrame(rows)
        old = pd.read_csv(OUT / f"worldbroad16_{split}.csv")
        ref = old.query("lag==128 and scope=='all' and design=='swing_vs_direct' and endpoint=='win'")
        cur = frame.query("split==@split and scope=='all' and design=='state_race_vs_state'")
        np.testing.assert_allclose(ref[["one", "two"]], cur[["one", "two"]], atol=1e-7)
        print(split, cur.difference.item(), flush=True)
    frame.to_csv(OUT / "worldmatched16.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
