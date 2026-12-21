"""Does predicting who lands the next firearm hit help value a retake?
Condition a plant-anchored win update on realized next-hit side within
three seconds in training. At inference, average all three branches.
Ties across teams share the no-unique-side branch. Development only.
"""

import numpy as np
import pandas as pd
from fuseoffset16 import design, fit, outer
from gapdouble16 import setup
from history16 import OUT, development, load_forecasts


def targets(r, tick, n):
    cls = np.full(len(r), -1)
    for split in ("maps", "extra"):
        use = (r >= n) == (split == "extra")
        with np.load(OUT / f"fuseclash-{split}-local.npz") as z:
            np.testing.assert_array_equal((r[use], tick[use]), (z["r"], z["tick"]))
            cls[use] = z["cls"]
    assert np.isin(cls, [0, 1, 2]).all()
    return cls


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    r, tick, age, j, same, clean, forms = design()
    y = 1 - d.win.to_numpy()[r]
    cls = targets(r, tick, n)
    with np.load(OUT / "fusepulse-local.npz") as z:
        side = z["live"].reshape(-1, 2, 5).sum(2)
    # Branch 1 hurts CT, branch 2 hurts T.
    impact = np.eye(3)[np.broadcast_to(np.arange(3), (len(r), 3))][:, :, 1:]
    last = side[:, ::-1] == 1
    block = np.concatenate([impact, impact * last[:, None, :]], axis=2)
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        idx = r[use]
        with np.load(OUT / f"fuseclash-{split}-local.npz") as z:
            np.testing.assert_array_equal(cls[use], z["cls"])
            prob = {
                k: z[k]
                for k in (
                    "base",
                    "sight",
                    "full",
                    "rotate",
                    "wrong",
                    "lag",
                    "pair",
                    "pair_rotate",
                    "pair_forward",
                    "pair_reverse",
                    "forward",
                    "reverse",
                )
            }
        prob["equal"] = np.column_stack([prob["sight"][:, 0], np.tile((1 - prob["sight"][:, :1]) / 2, (1, 2))])
        np.testing.assert_allclose(prob["equal"].sum(1), 1)
        with np.load(OUT / f"fuseoffset-{split}-local.npz") as z:
            pred = {k: z[k] for k in ("score", "gain", "flow", "plant")}
        for key in ("score", "gain"):
            x = forms[key]
            candidate = np.full((len(r), 3), np.nan)
            for a, b, p in outer(split, r, j):
                # Use the observed training branch only. All test rows use the same hypothetical branch.
                for h in range(3):
                    which = np.where(a, cls, h)
                    candidate[b, h] = fit(np.c_[x, block[np.arange(len(r)), which]], y, p, a, b)
            for name, v in prob.items():
                pred[key + "_" + name] = (candidate[use] * v).sum(1)
        assert all(np.isfinite(v).all() for v in pred.values())
        np.savez_compressed(OUT / f"fuseimpact-{split}-local.npz", r=idx, tick=tick[use], **pred)
        for scope, m in dict(all=r >= 0, same=same, clean=clean).items():
            sel = m[use]
            target = y[use][sel]
            diff = setup(d, idx[sel])
            score = {k: (v[sel] - target) ** 2 for k, v in pred.items()}
            for k, v in pred.items():
                row = dict(
                    split=split,
                    scope=scope,
                    model=k,
                    n=len(target),
                    rate=target.mean(),
                    forecast=v[sel].mean(),
                    brier=score[k].mean(),
                )
                for ref in ("plant", "flow", "score", "gain", "gain_base", "gain_equal", "gain_sight", "gain_rotate"):
                    row.update({ref + "_" + name: t for name, t in diff(score[ref] - score[k]).items()})
                rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "fuseimpact.csv", index=False)
    print(
        out.query("scope in ('all','clean') and model in ('gain_pair','gain_sight')")[
            [
                "split",
                "model",
                "scope",
                "brier",
                "gain_gain",
                "gain_low",
                "gain_high",
                "gain_equal_gain",
                "gain_equal_low",
                "gain_equal_high",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
