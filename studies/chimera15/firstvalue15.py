"""Apply a fixed log-odds adjustment based on the predicted first roster change."""

import sys

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from markshift15 import update
from revision15 import windows
from swing15 import DEST, load_forecasts, weights


def main(neural):
    from features14 import development

    dev, _, m = load_forecasts()
    _, h, _, _ = development()
    n = len(dev)
    prev, groups = windows(dev, h)
    y = dev.win.to_numpy()
    base = m["candidate"]["win"][:, 1].astype(float)
    rows = []
    for suffix in ("", "maps"):

        def balance(key, suffix=suffix):
            p = np.load(DEST / f"firstout{suffix}-local-{key}.npy").astype(float)
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
            assert (p[:, :10][h[:n, -1, :, 5] <= 0] == 0).all()
            return p[:, 5:10].sum(1) - p[:, :5].sum(1)

        route = balance("moving" if neural else "routetree")
        direct = balance("direct" if neural else "directtree")
        change = route - route[np.where(prev < 0, np.arange(n), prev)]
        deltas = dict(
            candidate=np.zeros(n), direct=direct, route=route, change=change, reverse=-change, increment=route - direct
        )
        loss = {k: (update(base, 0.5 * v, "win") - y) ** 2 for k, v in deltas.items()}
        for group, mask in dict(
            all=np.ones(n, bool), ten=groups["ten"], quiet=groups["quiet"], stable=groups["stable"]
        ).items():
            frame = dev[mask]
            w = weights(frame)
            for ctrl, key in (
                ("candidate", "route"),
                ("direct", "route"),
                ("candidate", "increment"),
                ("candidate", "change"),
                ("reverse", "change"),
            ):
                old, new = loss[ctrl][mask], loss[key][mask]
                rows.append(
                    dict(
                        split=suffix or "teams",
                        group=group,
                        control=ctrl,
                        recipe=key,
                        windows=len(frame),
                        reference=w @ old,
                        brier=w @ new,
                        **interval(frame, w, old - new),
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(DEST / ("firstvaluenet.csv" if neural else "firstvalue.csv"), index=False)
    print(table.query("group=='quiet'").round(6).to_string(index=False))


if __name__ == "__main__":
    main("--neural" in sys.argv)
