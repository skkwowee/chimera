"""Recombine change and direction forecasts while retaining ending probabilities."""

import numpy as np
import pandas as pd
from compose15 import replace
from sequence15 import EPOCHS
from swing15 import DEST, load_forecasts


def offset(p, delta):
    return p / (p + (1 - p) * np.exp(-delta))


def forecasts(ref):
    p = ref["endpoint"].astype(float)
    change = p[:, [0, 2]].sum(1) / p[:, :3].sum(1)
    q = np.concatenate([np.load(DEST / f"{k}-17-1-1.npy") for k in ["rep", "seq"]])[:, EPOCHS.index(12)].mean(0)
    change = offset((change + q) / 2, 0.1)
    direction = ref["direction"][:, 1].astype(float)
    teams = np.load(DEST / "ratedirection-17-teams.npy")[:, EPOCHS.index(8)].mean(0)
    return change, direction, 0.75 * direction + 0.25 * teams


def combine(p, change, direction, share):
    out = replace(p, change)
    pair = out[:, [0, 2]]
    prob = np.column_stack([1 - direction, direction])
    out[:, [0, 2]] = (1 - share) * pair + share * pair.sum(1, keepdims=True) * prob
    np.testing.assert_array_equal(out[:, 3:], p[:, 3:])
    np.testing.assert_allclose(out.sum(1), 1, atol=1e-6)
    np.testing.assert_allclose(out[:, [0, 2]].sum(1) / out[:, :3].sum(1), change)
    return out


def summary(d, y, ref, out):
    from report14 import report

    table = report(d, y, ref, {**ref, "endpoint": out})["summary"]
    return table[table.task == "endpoint"].drop(columns="recommend")


def main():
    d, y, models = load_forecasts()
    ref = models["candidate"]
    p = ref["endpoint"].astype(float)
    grid = pd.read_csv(DEST / "factor.csv").set_index(["recipe", "epoch", "share"])
    assert len(grid) == 108 and grid.index.is_unique
    rows = []
    for recipe in sorted(set(grid.index.get_level_values(0))):
        a = np.load(DEST / f"factor-{recipe}.npy")
        assert a.shape == (3, len(EPOCHS), len(d), 5) and np.isfinite(a).all()
        q = a[:, EPOCHS.index(12)].astype(float).mean(0)
        result = summary(d, y, ref, 0.75 * p + 0.25 * q).assign(recipe=recipe)
        np.testing.assert_allclose(result.candidate.iloc[0], grid.loc[(recipe, 12, 0.25), "brier"])
        rows.append(result)
    table = pd.concat(rows, ignore_index=True)
    table.to_csv(DEST / "factor_paired.csv", index=False)
    print(table[["recipe", "gain", "lower", "upper", "improved"]].round(6).to_string(index=False))
    change, base, teams = forecasts(ref)
    old = combine(p, change, base, 0.5)
    old_score = (
        pd.read_csv(DEST / "six_endpoint.csv").query("recipe=='mix0.5_shift0.1' and direction==0.5").candidate.iloc[0]
    )
    np.testing.assert_allclose(summary(d, y, ref, old).candidate.iloc[0], old_score)
    rows = []
    for name, prob in [("pool18", base), ("teams", teams)]:
        for shift in [0, 0.15]:
            direction = offset(prob, shift)
            for share in [0.5, 1]:
                out = combine(p, change, direction, share)
                if share == 1:
                    np.testing.assert_allclose(out[:, 2] / out[:, [0, 2]].sum(1), direction)
                result = summary(d, y, ref, out)
                paired = summary(d, y, {**ref, "endpoint": old}, out)
                rows.append(
                    result.assign(
                        model=name,
                        shift=shift,
                        share=share,
                        extra=paired.gain.iloc[0],
                        extra_lower=paired.lower.iloc[0],
                        extra_upper=paired.upper.iloc[0],
                    )
                )
    table = pd.concat(rows, ignore_index=True)
    table.to_csv(DEST / "integrated.csv", index=False)
    print(
        table[["model", "shift", "share", "candidate", "gain", "improved", "extra", "extra_lower", "extra_upper"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
