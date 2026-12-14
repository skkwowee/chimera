"""Assess the fixed change-only update across two seed blocks and matched controls."""

from itertools import combinations

import numpy as np
import pandas as pd
from candidate15 import construct
from checkroles15 import contrasts
from compose15 import replace
from integrate15 import summary
from swing15 import DEST, load_forecasts, weights


def change(p):
    return p[:, [0, 2]].sum(1) / p[:, :3].sum(1)


def predictions(key="marginal"):
    a = np.concatenate([np.load(DEST / f"{prefix}-{key}.npy") for prefix in ["scene", "repeatscene"]])
    assert a.shape == (6, 12396, 3) and (a >= 0).all()
    np.testing.assert_allclose(a.sum(2), 1, atol=1e-5)
    return a[:, :, [0, 2]].sum(2)


def update(p, q):
    return replace(p, 0.75 * change(p) + 0.25 * q.mean(0))


def main():
    d, y, m = load_forecasts()
    ref = m["candidate"]
    initial = construct(ref)
    old = initial["both"]
    a = predictions()
    new = update(old, a)
    choices = {"pool18": ref["endpoint"].astype(float), "offsets": initial["offsets"], "selected": old, "six": new}
    for key in ["noaux", "shuffle", "marginalstatus", "marginal"]:
        q = np.load(DEST / f"repeatscene-{key}.npy")[:, :, [0, 2]].sum(2)
        choices[key] = update(old, q)
    valid = y < 3
    outside = d["map"].ne("nuke").to_numpy()
    w = weights(d)
    truth = np.eye(5)[y]
    losses = {k: np.square(v - truth).sum(1) for k, v in choices.items()}
    records = []
    for ctrl, name in [
        ("pool18", "six"),
        ("offsets", "six"),
        ("selected", "six"),
        ("noaux", "marginal"),
        ("shuffle", "marginal"),
        ("marginalstatus", "marginal"),
    ]:
        row = summary(d, y, {**ref, "endpoint": choices[ctrl]}, choices[name])
        delta = losses[ctrl] - losses[name]
        np.testing.assert_allclose(row.gain.iloc[0], w @ delta)
        records.append(
            row.assign(control_name=ctrl, recipe=name, outside_gain=np.average(delta[outside], weights=w[outside]))
        )
    result = pd.concat(records, ignore_index=True)
    changes = contrasts(
        d[valid], (y[valid] != 1).astype(int), {k: change(p)[valid] for k, p in choices.items()}, "selected"
    )
    rows = []
    for n in range(1, 7):
        scores = []
        for idx in combinations(range(6), n):
            p = update(old, a[list(idx)])
            scores.append(w @ np.square(p - truth).sum(1))
        rows.append(
            dict(
                seeds=n,
                subsets=len(scores),
                minimum=min(scores),
                mean=np.mean(scores),
                maximum=max(scores),
                better=int((np.array(scores) < w @ losses["selected"]).sum()),
            )
        )
    sensitivity = pd.DataFrame(rows)
    np.testing.assert_allclose(sensitivity.iloc[-1]["mean"], result.candidate.iloc[0])
    for prefix, q in [("scene", a[:3]), ("repeatscene", a[3:])]:
        expected = pd.read_csv(DEST / f"{prefix}_endpoint.csv").query("recipe=='marginal'").candidate.item()
        np.testing.assert_allclose(w @ np.square(update(old, q) - truth).sum(1), expected)
    for key, table in [("endpoint", result), ("change", changes), ("seeds", sensitivity)]:
        table.to_csv(DEST / f"sixscene_{key}.csv", index=False)
    print(
        result[["control_name", "recipe", "candidate", "gain", "lower", "upper", "outside_gain", "improved"]]
        .round(6)
        .to_string(index=False)
    )
    print(
        changes[["recipe", "brier", "precision", "recall", "ap", "recall_at_two_thirds"]]
        .round(6)
        .to_string(index=False)
    )
    print(sensitivity.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
