"""Audit five-second player and low-motion forecasts following auxiliary supervision."""

import numpy as np
import pandas as pd
from candidate15 import construct
from latecurve15 import curve, data
from matchedplayers15 import compare
from onset15 import MODES
from roster15 import evaluate
from sixscene15 import change, update
from swing15 import DEST, load_forecasts


def main(study="onset", modes=MODES):
    from features14 import development

    d, y, m = load_forecasts()
    base = construct(m["candidate"])["both"]
    f, changed, late, w, _ = data(False)
    frame, h, _, _ = development()
    pd.testing.assert_frame_equal(f, frame.loc[f.index, f.columns], check_dtype=False)
    x = h[f.index]
    active = x[:, -1, :, 5] > 0
    moved = np.linalg.norm(x[:, -1, :, :3] - x[:, -3, :, :3], axis=-1) >= 100
    low = active.all(1) & (moved.sum(1) < 5)
    assert (low & late).sum() == 257
    people = {}
    rows = []
    for k in ("control", *modes):
        prefix, name = ("permutationbase", "partial") if k == "control" else (study, k)
        people[k] = np.load(DEST / f"{prefix}-players-{name}.npy")
        q = np.load(DEST / f"{prefix}-{name}.npy")
        if k == "control":
            np.testing.assert_allclose(q, np.load(DEST / "equal-partial-partial.npy"), rtol=0, atol=1e-6)
        p = change(update(base, q[:, :, [0, 2]].sum(2)))[f.index]
        for group, mask in [("low", low), ("all", np.ones(len(f), bool))]:
            use = mask & (late | ~changed)

            def rate(selection, prob=p):
                return np.average(prob[selection] > 0.5, weights=w[selection])

            recall, area = curve(late[use], p[use], w[use], 0.05)
            rows.append(
                dict(
                    recipe=k,
                    group=group,
                    windows=mask.sum(),
                    late_windows=(late & mask).sum(),
                    recall=rate(mask & late),
                    false_alarm=rate(mask & ~changed),
                    at_five_percent=recall,
                    mean_recall=area,
                    brier=np.average((p[mask] - changed[mask]) ** 2, weights=w[mask]),
                )
            )
    roster = evaluate(people)
    pairs = pd.concat(
        [compare({"variant": people[k][y < 3], "control": people["control"][y < 3]}).assign(recipe=k) for k in modes]
    )
    table = pd.DataFrame(rows)
    for key, df in [("roster", roster), ("pairs", pairs), ("low", table)]:
        df.to_csv(DEST / f"{study}_{key}.csv", index=False)
    print(roster.query("task=='all' and subset=='all'").round(6).to_string(index=False))
    print(table.round(6).to_string(index=False))
    print(pairs.query("task=='movement' and subset=='all'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
