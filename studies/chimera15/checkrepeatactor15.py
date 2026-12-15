"""Compare original and fresh seeds on both advantage direction and change detection."""

import sys

import numpy as np
import pandas as pd
from candidate15 import construct
from checkactor15 import metrics
from checkroles15 import contrasts
from checkstagedtime15 import load, merge
from integrate15 import summary
from motiongain15 import motion
from repeatactor15 import MODES
from sixscene15 import change, update
from swing15 import DEST, load_forecasts, weights
from transitions15 import targets


def main(test=False):
    from features14 import development

    d, y, m = load_forecasts()
    f, h, r, labels = development()
    np.testing.assert_array_equal(labels[: len(d)], y)
    t = targets(f, h, r)[0][: len(y), :, 1]
    active = h[: len(y), -1, :, 5] > 0
    ten = active.all(1) & (t > 0).any(1)
    valid = y < 3
    assert ten.sum() == 4732 and (ten & (y != 1)).sum() == 658
    base = construct(m["candidate"])["both"]
    data = {"control": merge("permutationbase", "partial")}
    np.testing.assert_allclose(data["control"][0], np.load(DEST / "refitfine-partial.npy"), rtol=0, atol=1e-6)
    for k in MODES:
        data[k] = (load if test else merge)("actor", k)
    records = []
    endpoints = []
    direct = []
    blocks = [("first", slice(3))]
    if not test:
        blocks.extend([("second", slice(3, 6)), ("six", slice(6))])
    for block, s in blocks:
        raw = {k: a[s].mean(0) for k, (a, _) in data.items()}
        forecasts = {k: update(base, a[s][:, :, [0, 2]].sum(2)) for k, (a, _) in data.items()}
        for k in MODES:
            endpoints.append(
                summary(d, y, {**m["candidate"], "endpoint": forecasts["control"]}, forecasts[k]).assign(
                    recipe=k, block=block
                )
            )
            refs = {"control": raw["control"]}
            if k != "exchange":
                swap = np.load(DEST / f"actor-swap-{k}.npy")
                if not test:
                    fresh = np.load(DEST / f"repeatactor-swap-{k}.npy")
                    np.testing.assert_allclose(
                        fresh[:, ~active.all(1)], data[k][0][3:, ~active.all(1)], rtol=0, atol=1e-7
                    )
                    swap = np.concatenate([swap, fresh])
                refs.update(exchange=raw["exchange"], rotated=swap[s].mean(0))
            for name, ref in refs.items():
                direct.extend(dict(row, block=block) for row in metrics(d, y, raw[k], ref, k, name, ten))
        for group, mask in [("all", valid), ("ten", ten)]:
            p = {k: change(v)[mask] for k, v in forecasts.items()}
            records.append(contrasts(d[mask], (y[mask] != 1).astype(int), p).assign(group=group, block=block))
    scores = pd.concat(records)
    original = pd.read_csv(DEST / "actor_change.csv").set_index("recipe")
    first = scores.query("group=='all' and block=='first'")
    np.testing.assert_allclose(first.brier, original.loc[first.recipe].brier, atol=1e-10)
    print(
        scores.query("recipe=='shared'")[["block", "group", "brier", "gain", "lower", "upper", "improved"]]
        .round(6)
        .to_string(index=False)
    )
    direction = pd.DataFrame(direct)
    print(direction.query("task=='direction' and recipe=='shared'").round(6).to_string(index=False))
    if test:
        return
    wt = weights(d[ten])
    errors = {}
    for k, (_, p) in data.items():
        err = motion(p, active, t)[1]
        team = (change(forecasts[k]) - (y != 1)) ** 2
        errors[k] = np.stack([err, team], 1)[ten]
    both = []
    for k in MODES:
        gain = (
            pd.DataFrame(wt[:, None] * (errors["control"] - errors[k]))
            .groupby(d.series.to_numpy()[ten])
            .sum()
            .to_numpy()
        )
        both.append(
            dict(recipe=k, movement_gain=gain[:, 0].sum(), change_gain=gain[:, 1].sum(), both=(gain > 0).all(1).sum())
        )
    for name, table in [
        ("change", scores),
        ("endpoint", pd.concat(endpoints)),
        ("direct", direction),
        ("joint", pd.DataFrame(both)),
    ]:
        table.to_csv(DEST / f"repeatactor_{name}.csv", index=False)


if __name__ == "__main__":
    main("--test" in sys.argv)
