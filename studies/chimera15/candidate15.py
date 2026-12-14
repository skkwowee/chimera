"""Build coherent five-class forecasts and compare to calibration-only controls."""

import numpy as np
import pandas as pd
from checkend15 import ending
from integrate15 import combine, forecasts, offset, summary
from swing15 import DEST, load_forecasts


def construct(ref):
    p = ref["endpoint"].astype(float)
    change, baseline, team = forecasts(ref)
    end = offset(p[:, 3:].sum(1), 0.2)
    original = p[:, [0, 2]].sum(1) / p[:, :3].sum(1)
    result = {}
    for name, q, direction in [
        ("offsets", offset(original, 0.2), baseline),
        ("new_change", change, baseline),
        ("new_direction", offset(original, 0.2), team),
        ("both", change, team),
    ]:
        out = ending(combine(p, q, offset(direction, 0.15), 1), end)
        np.testing.assert_allclose(out[:, 2] / out[:, [0, 2]].sum(1), offset(direction, 0.15))
        np.testing.assert_allclose(out[:, [0, 2]].sum(1) / out[:, :3].sum(1), q)
        result[name] = out
    return result


def main():
    d, y, m = load_forecasts()
    ref = m["candidate"]
    forecasts = construct(ref)
    rows = []
    for key, start in [("pool18", ref["endpoint"]), ("offsets", forecasts["offsets"])]:
        for name, out in forecasts.items():
            if name == key:
                continue
            rows.append(summary(d, y, {**ref, "endpoint": start}, out).assign(recipe=name, reference=key))
    table = pd.concat(rows, ignore_index=True)
    checked = pd.read_csv(DEST / "end_impact.csv").query("recipe=='offset0.2' and control_name=='integrated'")
    np.testing.assert_allclose(table.query("recipe=='both'").candidate, checked.candidate.iloc[0])
    table.to_csv(DEST / "candidate.csv", index=False)
    print(
        table[["reference", "recipe", "candidate", "candidate_accuracy", "gain", "lower", "upper", "improved"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
