"""Compare each six-seed block and the twelve-seed average on held-out development series."""

import sys

import numpy as np
import pandas as pd
from candidate15 import construct
from compare15 import evaluate
from integrate15 import offset, summary
from proxy15 import MODES
from sixscene15 import update
from swing15 import DEST, load_forecasts
from transitions15 import targets


def main(test=False):
    from features14 import development

    d, y, m = load_forecasts()
    frame, h, r, labels = development()
    np.testing.assert_array_equal(labels[: len(d)], y)
    t = targets(frame, h, r)[0][: len(y), :, 1]
    changed = np.isin(y, [0, 2])
    ten = changed & (h[: len(y), -1, :, 5] > 0).all(1) & (t > 0).any(1)
    assert ten.sum() == 658
    prior = m["candidate"]
    base = update(construct(prior)["both"], np.load(DEST / "refitfine-partial.npy")[:, :, [0, 2]].sum(2))
    fixed = base[:, 2] / base[:, [0, 2]].sum(1)
    prefixes = ["proxy"] if test else ["proxy", "repeatproxy"]
    data = {k: np.concatenate([np.load(DEST / f"{p}-{k}.npy") for p in prefixes]) for k in MODES}
    assert all(q.shape == (6 * len(prefixes), len(y)) and ((q >= 0) & (q <= 1)).all() for q in data.values())
    if not test:
        pd.testing.assert_frame_equal(
            pd.read_csv(DEST / "proxy_coverage.csv"), pd.read_csv(DEST / "repeatproxy_coverage.csv")
        )
    scores = []
    endpoints = []
    blocks = [("first", slice(6))]
    if not test:
        blocks.extend([("second", slice(6, 12)), ("twelve", slice(12))])
    for block, s in blocks:
        blend = {
            k: offset(0.75 * prior["direction"][:, 1].astype(float) + 0.25 * q[s].mean(0), 0.15)
            for k, q in data.items()
        }
        if block == "first":
            np.testing.assert_allclose(blend["off"], fixed, atol=1e-7)
        for group, mask in [("all", changed), ("ten", ten)]:
            for ref in ["off", "shuffle", "neutral", "current"]:
                p = fixed if ref == "current" else blend[ref]
                table = evaluate(d[mask], (y[mask] == 2).astype(int), p[mask], {k: v[mask] for k, v in blend.items()})
                scores.append(table.assign(block=block, group=group, control=ref))
        for key, p in blend.items():
            new = base.copy()
            new[:, [0, 2]] = base[:, [0, 2]].sum(1, keepdims=True) * np.column_stack([1 - p, p])
            endpoints.append(summary(d, y, {**prior, "endpoint": base}, new).assign(block=block, recipe=key))
    out = pd.concat(scores)
    previous = (
        pd.read_csv(DEST / "proxy_direction.csv")
        .query("block=='six' and model=='blend' and control=='off'")
        .set_index(["group", "recipe"])
    )
    selected = out.query("block=='first' and control=='off' and recipe!='off'").set_index(["group", "recipe"])
    np.testing.assert_allclose(selected.brier, previous.loc[selected.index].brier, atol=1e-10)
    print(
        out.query("recipe=='sign' and control=='off'")[
            ["block", "group", "brier", "gain", "lower", "upper", "improved"]
        ]
        .round(6)
        .to_string(index=False)
    )
    if not test:
        out.to_csv(DEST / "repeatproxy_direction.csv", index=False)
        pd.concat(endpoints).to_csv(DEST / "repeatproxy_endpoint.csv", index=False)


if __name__ == "__main__":
    main("--test" in sys.argv)
