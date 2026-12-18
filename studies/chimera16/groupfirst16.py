"""Do separated players and grouped allies contact opponents in a particular order?"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    possible = np.load(OUT / "pastview-local.npz")["possible"][:n, -5:]
    dead = np.load(OUT / "outcomes-local.npz")["when"][:n]
    forecast = np.load(OUT / "fallcredit-maps-local.npz")["pred"]
    rows = []
    for side in (0, 1):
        team = np.arange(5) + side * 5
        opp = np.arange(5) + (1 - side) * 5
        start = h[:n, -5][:, team]
        live = start[..., 5] > 0
        xy = start[..., :3]
        dist = np.linalg.norm(xy[:, :, None] - xy[:, None], axis=-1)
        nearest = np.where(live[:, None, :] & ~np.eye(5, dtype=bool), dist, np.inf).min(2)
        order = np.argsort(np.where(live, nearest, -1), axis=1)
        lone = order[:, -1]
        r = np.arange(n)
        # Require the farthest player to have materially less support.
        eligible = (live.sum(1) >= 3) & (nearest[r, lone] >= nearest[r, order[:, -2]] + 150)
        stable = (h[:n, -1, :, 5] > 0) == (h[:n, -5, :, 5] > 0)
        out = possible[:, :, team][:, :, :, opp]
        inc = possible[:, :, opp][:, :, :, team].transpose(0, 1, 3, 2)
        solo = np.arange(5) == lone[:, None]
        loss = ((dead[:, team] > 0) & (dead[:, team] <= 128)).any(1)
        win = dev.win.to_numpy() if not side else 1 - dev.win.to_numpy()
        error = win - (forecast if not side else 1 - forecast)
        for cue, v in [("either", out | inc), ("out", out), ("in", inc)]:
            starts = v[:, 1:] & ~v[:, :-1]
            first = np.where(starts.any(-1), np.arange(1, 5)[None, :, None], 99).min(1)
            a = first[r, lone]
            b = np.where(solo, 99, first).min(1)
            kind = np.select(
                [(a == 99) & (b == 99), a == 99, b == 99, a == b, a < b],
                ["none", "group_only", "alone_only", "same", "alone_first"],
                default="group_first",
            )
            for phase, mask in [
                ("all", eligible),
                ("stable", eligible & stable.all(1)),
                ("retake", eligible & (h[:n, -5, 0, 13] > 0) & (side == 1)),
            ]:
                for key in np.unique(kind[mask]):
                    m = mask & (kind == key)
                    rows.append(
                        dict(
                            side=side,
                            cue=cue,
                            phase=phase,
                            order=key,
                            windows=m.sum(),
                            series=dev.series[m].nunique(),
                            loss2=loss[m].sum(),
                            wins=win[m].sum(),
                            residual=error[m].mean(),
                            stable=stable[m].all(1).sum(),
                        )
                    )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "groupfirst.csv", index=False)
    print(
        frame[(frame.cue == "either") & ((frame.phase == "retake") | frame.order.str.endswith("_first"))].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
