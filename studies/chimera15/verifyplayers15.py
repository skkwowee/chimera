"""Hold team probabilities fixed and compare equal-cost player ensembles."""

import numpy as np
import pandas as pd
from candidate15 import construct
from checkfine15 import partial
from reconcile15 import reconcile
from roster15 import evaluate
from sixscene15 import update
from swing15 import DEST, load_forecasts, weights
from transitions15 import targets


def main():
    from features14 import development

    d, y, m = load_forecasts()
    frame, h, r, labels = development()
    np.testing.assert_array_equal(y, labels[: len(y)])
    t, idx = targets(frame, h, r)
    active = h[: len(y), -1, :, 5] > 0
    linked = idx[: len(y)] >= 0
    truth = t[: len(y), :, 1][linked]
    valid = truth >= 0
    np.testing.assert_array_equal(active[linked], valid)
    w = weights(d[linked])
    fitted = np.load(DEST / "refitfine-partial.npy")
    np.testing.assert_array_equal(fitted, partial())
    team = update(construct(m["candidate"])["both"], fitted[:, :, [0, 2]].sum(2))[:, :3]
    team /= team.sum(1, keepdims=True)

    def load(key):
        return np.load(DEST / f"{key}.npy").astype(float)

    a = load("permutation-players-strong")
    b = load("repeatpermutation-players-strong")
    c = load("distance-players-allmoving")
    models = {
        "strong": (a + b) / 2,
        "mixed": (c + b) / 2,
        "control_mix": (load("permutationbase-players-partial") + b) / 2,
        "strong_three": a,
        "distance_three": c,
    }
    rows = []
    forecasts = {}
    errors = {}
    for k, p in models.items():
        q, _ = reconcile(p, active, team)
        forecasts[k] = q
        error = (np.square(q[linked] - np.eye(5)[truth.clip(min=0)]).sum(2) * valid).sum(1) / valid.sum(1)
        errors[k] = error
    for key, ref in [("mixed", "strong"), ("mixed", "control_mix"), ("distance_three", "strong_three")]:
        diff = pd.Series(w * (errors[ref] - errors[key])).groupby(d[linked].series.to_numpy()).sum() * 16
        assert len(diff) == 16
        lo, hi = np.quantile(np.random.default_rng(1515).choice(diff.to_numpy(), (20000, 16)).mean(1), [0.025, 0.975])
        rows.append(
            dict(
                recipe=key,
                reference=ref,
                brier=w @ errors[key],
                baseline=w @ errors[ref],
                gain=diff.mean(),
                improved=(diff > 0).sum(),
                lower=lo,
                upper=hi,
            )
        )
    prior = pd.read_csv(DEST / "reconcile_loss.csv").query("recipe=='strong_adjusted'").player.item()
    np.testing.assert_allclose(w @ errors["strong"], prior, atol=1e-9, rtol=0)
    result = pd.DataFrame(rows)
    roster = evaluate(forecasts)
    result.to_csv(DEST / "verifyplayers_loss.csv", index=False)
    roster.to_csv(DEST / "verifyplayers_roster.csv", index=False)
    print(result.round(6).to_string(index=False))
    print(roster.query("task=='all' and subset=='all'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
