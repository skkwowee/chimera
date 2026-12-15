"""Measure assignment and timing together, separately and by matched seed block."""

import sys

import numpy as np
import pandas as pd
from candidate15 import construct
from checkroles15 import contrasts
from integrate15 import summary
from motiongain15 import motion
from sixscene15 import change, update
from swing15 import DEST, load_forecasts, weights
from transitions15 import targets


def load(prefix, key):
    q = np.load(DEST / f"{prefix}-{key}.npy")
    p = np.load(DEST / f"{prefix}-players-{key}.npy")
    assert q.shape in ((3, 12396, 3), (6, 12396, 3)) and p.shape == (12396, 10, 5)
    for a in [p, q]:
        assert (a >= 0).all()
        np.testing.assert_allclose(a.sum(-1), 1, atol=1e-5)
    return q, p


def merge(prefix, key):
    a, x = load(prefix, key)
    b, y = load("repeat" + prefix, key)
    return np.concatenate([a, b]), (x + y) / 2


def main(test=False):
    from features14 import development

    d, y, m = load_forecasts()
    frame, h, r, labels = development()
    np.testing.assert_array_equal(labels[: len(d)], y)
    t = targets(frame, h, r)[0][: len(d), :, 1]
    active = h[: len(d), -1, :, 5] > 0
    valid = y < 3
    linked = (t > 0).any(1)
    assert (linked.sum(), (linked & active.all(1)).sum()) == (11618, 4732)
    base = construct(m["candidate"])["both"]
    data = {"control": load("fineplayer", "partial"), "timing": merge("timing", "both")}
    np.testing.assert_allclose(data["control"][0], np.load(DEST / "refitfine-partial.npy"), rtol=0, atol=1e-6)
    if not test:
        data.update(early=merge("curriculum", "early"), combined=load("stagedtime", "combined"))
    results = []
    endpoints = []
    for block, s in [("first", slice(3)), ("second", slice(3, 6)), ("six", slice(6))]:
        out = {key: update(base, q[s][:, :, [0, 2]].sum(2)) for key, (q, _) in data.items()}
        for key, p in out.items():
            if key != "control":
                endpoints.append(
                    summary(d, y, {**m["candidate"], "endpoint": out["control"]}, p).assign(recipe=key, block=block)
                )
        for group, mask in [("all", valid), ("ten", valid & active.all(1))]:
            probs = {key: change(p)[mask] for key, p in out.items()}
            for ref in ("control", "timing"):
                results.append(
                    contrasts(d[mask], (y[mask] != 1).astype(int), probs, ref).assign(
                        block=block, group=group, reference=ref
                    )
                )
    rows = []
    for group, mask in [("linked", linked), ("ten", linked & active.all(1))]:
        errors = {}
        w = weights(d[mask])
        for key, (_, p) in data.items():
            move = motion(p, active, t)[1]
            team = (change(out[key]) - (y != 1)) ** 2
            errors[key] = np.stack([move, team], 1)[mask]
        for ref in ("control", "timing"):
            for key, e in errors.items():
                g = pd.DataFrame((errors[ref] - e) * w[:, None]).groupby(d.series.to_numpy()[mask]).sum().to_numpy()
                assert g.shape == (16, 2) and np.isfinite(g).all()
                rows.append(
                    dict(
                        group=group,
                        reference=ref,
                        recipe=key,
                        windows=mask.sum(),
                        movement_gain=g[:, 0].sum(),
                        team_gain=g[:, 1].sum(),
                        movement_better=(g[:, 0] > 0).sum(),
                        team_better=(g[:, 1] > 0).sum(),
                        both=(g > 0).all(1).sum(),
                    )
                )
    scores = pd.concat(results)
    joint = pd.DataFrame(rows)
    print(
        scores.query("reference=='control' and group=='all'")[
            ["block", "recipe", "brier", "gain", "lower", "upper", "improved"]
        ]
        .round(6)
        .to_string(index=False)
    )
    print(joint.round(6).to_string(index=False))
    if not test:
        for key, table in [("change", scores), ("jointgain", joint), ("endpoint", pd.concat(endpoints))]:
            table.to_csv(DEST / f"stagedtime_{key}.csv", index=False)


if __name__ == "__main__":
    main("--test" in sys.argv)
