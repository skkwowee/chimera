"""Evaluate player, assignment and advantage forecasts under identical seed budgets."""

import sys

import numpy as np
import pandas as pd
from candidate15 import construct
from checkroles15 import contrasts
from integrate15 import summary
from matchedplayers15 import compare
from midstate15 import MODES as MID
from permutation15 import MODES
from roster15 import evaluate
from sixscene15 import change, update
from swing15 import DEST, load_forecasts


def read(prefix, modes):
    people = {}
    forecasts = {}
    for name in modes:
        key = prefix + "base" if name == "partial" else prefix
        label = "control" if name == "partial" else name
        forecasts[label] = np.load(DEST / f"{key}-{name}.npy")
        people[label] = np.load(DEST / f"{key}-players-{name}.npy")
        assert forecasts[label].shape == (3, 12396, 3)
        np.testing.assert_allclose(forecasts[label].sum(2), 1, atol=1e-5)
    return forecasts, people


def main(prefix):
    assert prefix in ("first", "permutation", "midstate", "evidence", "timing")
    d, y, m = load_forecasts()
    valid = y < 3
    ref = m["candidate"]
    old = construct(ref)["both"]
    if prefix in ("evidence", "timing"):
        from evidence15 import MODES as evidence_modes
        from timing15 import MODES as timing_modes

        control = read("permutation", ("partial",))
        experiment = read(prefix, evidence_modes if prefix == "evidence" else timing_modes)
        blocks = {"first": tuple(a | b for a, b in zip(control, experiment, strict=True))}
    elif prefix == "midstate":
        blocks = {"first": read(prefix, MID)}
    else:
        modes = ("partial", *MODES)
        blocks = {"first": read("permutation", modes)}
        if prefix == "permutation":
            blocks["second"] = read("repeatpermutation", modes)
            a, b = blocks.values()
            blocks["six"] = (
                {k: np.concatenate((v, b[0][k])) for k, v in a[0].items()},
                {k: (v + b[1][k]) / 2 for k, v in a[1].items()},
            )
            np.testing.assert_allclose(
                blocks["six"][1]["control"], np.load(DEST / "fineplayer-players-partial.npy"), atol=1e-6, rtol=0
            )
    np.testing.assert_allclose(
        blocks["first"][0]["control"], np.load(DEST / "equal-partial-partial.npy"), atol=1e-6, rtol=0
    )
    metrics, results = [], []
    for key, (forecasts, _) in blocks.items():
        out = {k: update(old, v[:, :, [0, 2]].sum(2)) for k, v in forecasts.items()}
        metrics.append(
            contrasts(d[valid], (y[valid] != 1).astype(int), {k: change(p)[valid] for k, p in out.items()}).assign(
                block=key
            )
        )
        for k, p in out.items():
            if k != "control":
                results.append(summary(d, y, {**ref, "endpoint": out["control"]}, p).assign(recipe=k, block=key))
    if prefix in ("evidence", "timing"):
        comparator = "marginal" if prefix == "evidence" else "randomtime"
        against = [
            summary(d, y, {**ref, "endpoint": out[comparator]}, p).assign(recipe=k, reference=comparator)
            for k, p in out.items()
            if k != comparator
        ]
        comparison = pd.concat(against, ignore_index=True)
        comparison.to_csv(DEST / f"{prefix}_matched.csv", index=False)
        print(comparison[["recipe", "reference", "gain", "lower", "upper", "improved"]].round(6).to_string(index=False))
    people = blocks["six" if "six" in blocks else "first"][1]
    roster = evaluate(people)
    pairs = pd.concat(
        [
            compare({"variant": p[valid], "control": people["control"][valid]}).assign(recipe=k)
            for k, p in people.items()
            if k != "control"
        ]
    )
    for name, table in [
        ("endpoint", pd.concat(results)),
        ("change", pd.concat(metrics)),
        ("roster", roster),
        ("pairs", pairs),
    ]:
        table.to_csv(DEST / f"{prefix}_{name}.csv", index=False)
    print(
        pd.concat(results)[["block", "recipe", "candidate", "gain", "lower", "upper", "improved"]]
        .round(6)
        .to_string(index=False)
    )
    print(roster.query("task=='all' and subset=='all'").round(5).to_string(index=False))
    print(pairs.query("task=='movement' and subset!='route'").round(5).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "permutation")
