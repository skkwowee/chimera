"""From hypothetical opening identities to 11 unconditional sequences.

Multiply each directed pair probability by that pair's five conditional
outcome probabilities. Sum over all live pairs. The remaining probability
is no strict opener. Evaluation covers every snapshot, including no kills.

Hold total opening mass and direction fixed when redistributing pair weights
within each direction. Also mask the direct model's impossible outcomes for
a fairer comparison. The collapsed score ignores opener direction when
evaluating the four follow-up classes. All probabilities use present inputs.
"""

import numpy as np
import pandas as pd
from gapdouble16 import setup
from gapreplychain16 import labels
from history16 import OUT, development, load_forecasts


def sequences(split, h):
    with (
        np.load(OUT / f"gapopener-{split}-local.npz") as first,
        np.load(OUT / f"gapreplychain-{split}-local.npz") as second,
    ):
        for k in ("r", "i", "j"):
            np.testing.assert_array_equal(first[k], second[k])
        r, i, j = first["r"], first["i"], first["j"] - 5
        idx, start, rev, count = np.unique(r, return_index=True, return_inverse=True, return_counts=True)

        def pool(a):
            return np.add.reduceat(a, start, axis=0)

        p = first["first"]
        mass = pool(p)
        uniform = mass[rev] / count[rev, None]

        def marginal(a):
            return np.column_stack([np.bincount(5 * rev + a, v)[5 * rev + a] for v in p.T])

        independent = marginal(i) * marginal(j) / mass[rev]
        out = {}
        for k in ("base", "full", "wrong", "uniform", "independent", "normalized"):
            prior = {"uniform": uniform, "independent": independent, "normalized": first["normalized"]}.get(k, p)
            if k != "normalized":
                np.testing.assert_allclose(pool(prior), mass)
            conditional = second[k if k in ("base", "wrong") else "full"]
            joint = pool(prior[:, :, None] * conditional)
            np.testing.assert_allclose(joint.sum(2), pool(prior))
            out[k] = np.c_[1 - mass.sum(1), joint.reshape(len(idx), 10)]
    with np.load(OUT / f"gapreplydirect-{split}-local.npz") as f:
        np.testing.assert_array_equal(idx, f["r"])
        out["state"] = f["state"]
        out["direct"] = f["direct"]
    count = (h[idx, -1, :, 5] > 0).reshape(-1, 2, 5).sum(2)
    allowed = np.ones_like(out["full"], bool)
    for side in (0, 1):
        for k in (1, 2, 3, 4):
            allowed[:, 1 + 5 * side + k] = (count[:, 1 - side] > 1) & ((count[:, side] > 1) | (k in (1, 3)))
    assert not out["full"][~allowed].any()
    fixed = out["direct"] * allowed
    out["masked"] = fixed / fixed.sum(1, keepdims=True)
    for p in out.values():
        np.testing.assert_allclose(p.sum(1), 1)
        assert (p >= 0).all()
    return idx, out


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    killer, _, reply = labels(h)
    y = np.where(killer < 0, 0, 1 + reply + 5 * (killer // 5))
    rows = []
    for split in ("teams", "maps", "extra"):
        idx, pred = sequences(split, h)
        np.testing.assert_array_equal(idx, np.flatnonzero((np.arange(len(d)) >= n) == (split == "extra")))
        np.savez_compressed(OUT / f"gapreplymix-{split}-local.npz", r=idx, **pred)
        diff = setup(d, idx)
        target = np.eye(11)[y[idx]]

        def collapse(a):
            q = a[:, 1:].reshape(-1, 2, 5).sum(1)
            return np.c_[a[:, 0] + q[:, 0], q[:, 1:]]

        metrics = {}
        for name, p in pred.items():
            v = p[np.arange(len(idx)), y[idx]]
            assert (v > 0).all()
            metrics[name] = dict(
                brier=((p - target) ** 2).sum(1),
                logloss=-np.log(v),
                reply=((collapse(p) - collapse(target)) ** 2).sum(1),
            )
        for k, loss in metrics.items():
            for ctrl in ["base", "wrong", "masked", "direct", "uniform", "independent", "normalized"]:
                row = dict(
                    split=split,
                    model=k,
                    control=ctrl,
                    n=len(idx),
                    observed=(reply[idx] > 0).mean(),
                    forecast=1 - collapse(pred[k])[:, 0].mean(),
                )
                for metric, err in loss.items():
                    row[metric] = err.mean()
                    row.update({metric + "_" + key: v for key, v in diff(metrics[ctrl][metric] - err).items()})
                rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "gapreplymix.csv", index=False)
    print(table.query("model=='full'").round(7).to_string(index=False))


if __name__ == "__main__":
    main()
