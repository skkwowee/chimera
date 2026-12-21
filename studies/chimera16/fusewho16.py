"""Which players start the next round with more than 2,000 in gear?
Hold each team's distribution over counts fixed. Reallocate probability
only within each count, using individual odds under different predictors.
The score covers all possible subsets, without using the realized count.
"""

import numpy as np
import pandas as pd
from fusegear16 import inputs, labels
from fuserisk16 import sets
from gapdouble16 import setup
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts
from recoverrace16 import binary
from scipy.special import logit, softmax

BITS = (np.arange(32)[:, None] >> np.arange(5)) & 1


def reweight(p, live):
    selected = np.where(BITS[None].astype(bool), p[:, None], 1 - p[:, None]).prod(2)
    mass = selected @ np.eye(6)[BITS.sum(1)]
    assert not (p[~live] > 0).any()

    def assign(v):
        logits = logit(v.clip(1e-10, 1 - 1e-10)) @ BITS.T
        valid = (~live).astype(int) @ BITS.T == 0
        result = np.zeros_like(logits)
        for k in range(6):
            active = np.flatnonzero(live.sum(1) >= k)
            cells = np.ix_(active, BITS.sum(1) == k)
            conditional = softmax(np.where(valid[cells], logits[cells], -np.inf), axis=1)
            result[cells] = conditional * mass[active, k, None]
        np.testing.assert_allclose(result @ np.eye(6)[BITS.sum(1)], mass, atol=1e-9)
        np.testing.assert_allclose(result.sum(1), 1)
        return result

    np.testing.assert_allclose(assign(p), selected, atol=1e-8)
    return assign


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    r, tick, age, live, at, ix, models, _, quiet, _ = inputs()
    y = labels(ix, r, tick, at)[:, :, 0]
    assert not y[~live].any()
    rows = []
    i, j = np.where(live)
    peer = rotate(live)
    extra = models["place"][:, :, models["econ"].shape[2] :]
    econ = models["econ"][i, j]
    forms = dict(
        wrong=np.c_[econ, extra[i, peer[i, j]]],
        range_only=np.c_[econ, extra[i, j][:, [0, 1, 2, -2, -1]]],
        opponent=np.c_[econ, extra[i, j][:, [4, 7]]],
    )
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        with np.load(OUT / f"fusegear-{split}-local.npz") as z:
            np.testing.assert_array_equal((r[use], tick[use]), (z["r"], z["tick"]))
            prob = {k: z[k][:, :, 0] for k in ("econ", "place", "move", "full")}
        groups = list(sets(d, n, r, split))
        for name, x in forms.items():
            v = np.zeros_like(live, dtype=float)
            for a, b in groups:
                v[i[b[i]], j[b[i]]] = binary(x, y[i, j], a[i], b[i])
            prob[name] = v[use]
        idx = r[use]
        for team, sl in (("ct", slice(5, 10)), ("t", slice(0, 5))):
            target = y[use, sl]
            ok = live[use, sl]
            assign = reweight(prob["place"][:, sl], ok)
            grid = {k: assign(v[:, sl]) for k, v in prob.items()}
            truth = np.eye(32)[target @ (2 ** np.arange(5))]
            for scope, m in dict(
                all=idx >= 0, multiple=ok.sum(1) > 1, unchanged=quiet[use], first=age[use] == 3
            ).items():
                diff = setup(d, idx[m])
                loss = {k: ((v[m] - truth[m]) ** 2).sum(1) for k, v in grid.items()}
                for k, v in grid.items():
                    row = dict(
                        split=split,
                        team=team,
                        scope=scope,
                        model=k,
                        n=m.sum(),
                        rounds=len(np.unique(idx[m])),
                        brier=loss[k].mean(),
                        accuracy=(v[m].argmax(1) == truth[m].argmax(1)).mean(),
                    )
                    for ref in ("econ", "range_only", "opponent", "wrong", "place"):
                        row.update({ref + "_" + key: s for key, s in diff(loss[ref] - loss[k]).items()})
                    rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "fusewho.csv", index=False)
    print(
        out.query("scope in ('all','first') and model=='place'")[
            [
                "split",
                "team",
                "scope",
                "n",
                "brier",
                "econ_gain",
                "econ_low",
                "econ_high",
                "wrong_gain",
                "wrong_low",
                "wrong_high",
                "range_only_gain",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
