"""Score matched player assignments and team outcomes under swap supervision."""

import numpy as np
import pandas as pd
from assignment15 import MODES
from candidate15 import construct
from checkroles15 import contrasts
from compare15 import data
from integrate15 import summary
from matchedplayers15 import compare
from sceneblend15 import main as blend
from sixscene15 import change, update
from swing15 import DEST, load_forecasts


def main():
    blend("assignment")
    frame, y, _, valid = data()
    d, labels, m = load_forecasts()
    old = construct(m["candidate"])["both"]
    p = {}
    player = {}
    for key in MODES:
        a = np.load(DEST / f"assignment-{key}.npy")
        if key == "control":
            np.testing.assert_allclose(a, np.load(DEST / "scene-marginal.npy"), atol=1e-6)
        p[key] = update(old, a[:, :, [0, 2]].sum(2))
        player[key] = np.load(DEST / f"assignment-players-{key}.npy")[valid]
        np.testing.assert_allclose(player[key].sum(-1), 1, atol=1e-6)
    rows = []
    metrics = []
    for key in MODES[1:]:
        result = compare({"ranked": player[key], "baseline": player["control"]})
        rows.append(result.assign(recipe=key))
        metrics.append(summary(d, labels, {**m["candidate"], "endpoint": p["control"]}, p[key]).assign(recipe=key))
    table = pd.concat(rows, ignore_index=True)
    outcomes = pd.concat(metrics, ignore_index=True)
    changes = contrasts(frame, y, {k: change(v)[valid] for k, v in p.items()})
    for name, df in [("players", table), ("matched", outcomes), ("matched_change", changes)]:
        df.to_csv(DEST / f"assignment_{name}.csv", index=False)
    print(table.query("subset!='route'").round(6).to_string(index=False))
    print(outcomes[["recipe", "gain", "lower", "upper", "improved"]].round(6))


if __name__ == "__main__":
    main()
