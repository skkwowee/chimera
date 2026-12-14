"""Compare equal history lengths and average predictions under map and team exclusions."""

import numpy as np
import pandas as pd
from compare15 import data, evaluate
from swing15 import DEST, weights


def main():
    frame, y, _, valid = data()
    table = pd.read_csv(DEST / "mapcontext.csv").set_index("recipe")
    p = {}
    for name in ["short", "full", "relative", "relative_short", "xyz"]:
        prefix = "transfer" if name in ["short", "full"] else "mapcontext"
        a = np.load(DEST / f"{prefix}-{name}.npy")
        assert a.shape == (3, len(valid)) and np.isfinite(a).all()
        p[name] = a.mean(0)[valid]
        if name != "short":
            np.testing.assert_allclose(weights(frame) @ (p[name] - y) ** 2, table.loc[name, "brier"])
    p["local_mix"] = (p["relative_short"] + p["xyz"]) / 2
    p["standard_mix"] = (p["short"] + p["full"]) / 2
    paired = []
    for control, models in [
        ("full", ["xyz", "relative"]),
        ("short", ["relative_short", "local_mix", "standard_mix"]),
        ("standard_mix", ["local_mix"]),
    ]:
        paired.append(evaluate(frame, y, p[control], {k: p[k] for k in models}).assign(control=control))
    result = pd.concat(paired, ignore_index=True)
    result.to_csv(DEST / "matched_maps.csv", index=False)
    print(result[["recipe", "control", "brier", "gain", "lower", "upper", "improved"]].round(6).to_string(index=False))
    rows = []
    for name in sorted(frame["map"].unique()):
        mask = frame["map"].eq(name).to_numpy()
        w = weights(frame[mask])
        rows.append(
            dict(
                map=name,
                series=frame[mask].series.nunique(),
                windows=int(mask.sum()),
                **{k: w @ ((q[mask] - y[mask]) ** 2) for k, q in p.items()},
            )
        )
    detail = pd.DataFrame(rows)
    assert detail.windows.sum() == len(frame)
    detail.to_csv(DEST / "map_detail.csv", index=False)
    print(detail.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
