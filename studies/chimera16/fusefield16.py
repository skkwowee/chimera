"""State at completed plant and separate early casualty labels, development only.
Use the planter's recorded coordinates as a marker for route distance.
Retain both-team-live plants. No conditioning on later duration or attempts.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from fuseclock16 import rounds
from gaprecovery16 import geometry
from history16 import OUT, development, load_forecasts
from recoverfield16 import rays


def state(d):
    with np.load(OUT / "fusekit-local.npz") as z:
        assert len(z["done"]) == 83
        np.testing.assert_array_equal(z["lags"], [64, 32, 0])
        r, tick, x, clock, kit = [z[k] for k in ("r", "tick", "x", "clock", "kit")]
    live = x[:, -1, :, 5] > 0
    ok = live[:, :5].any(1) & live[:, 5:].any(1)
    r, tick, x, clock, kit, live = [v[ok] for v in (r, tick, x, clock, kit, live)]
    with np.load(OUT / "fuseclock-local.npz") as z:
        q = z["both"]
        np.testing.assert_array_equal((r, tick), (z["r"][q], z["tick"][q]))
        marker = z["bomb"][q]
    miss = (x[..., 5] <= 0) & live[:, None]
    x[miss] = np.broadcast_to(x[:, -1:], x.shape)[miss]
    line, route, _ = geometry(d, r, x[..., :3], marker)
    frame = d.iloc[r].reset_index(drop=True)
    wall, smoke = rays(frame, x[:, -1], clock)
    angle = degrees(x[:, -1])
    assert np.isfinite(angle).all()
    return dict(
        r=r,
        tick=tick,
        x=x,
        clock=clock,
        kit=kit[:, -1],
        live=live,
        marker=marker,
        miss=miss,
        line=line,
        route=route,
        wall=wall,
        smoke=smoke,
        angle=angle,
    )


def future(d, state):
    r = state["r"]
    first = np.full((len(r), 10), -1, int)
    saw = np.zeros(len(r), bool)
    for row, tick, marker, x, _ in rounds(d):
        i = np.searchsorted(r, row)
        if i >= len(r) or r[i] != row:
            continue
        assert not saw[i] and tick == state["tick"][i]
        np.testing.assert_allclose(marker, state["marker"][i])
        saw[i] = True
        np.testing.assert_array_equal(x[0, :, 0], state["x"][i, -1, :, 5])
        np.testing.assert_allclose(x[0, :, 2:5][state["live"][i]], state["x"][i, -1, :, :3][state["live"][i]])
        live = x[:641, :, 0] > 0
        # Ignore absent frames and require no resurrection within a round.
        dead = np.maximum.accumulate(live[::-1], axis=0)[::-1] == 0
        dead &= live.any(1)[:, None] & live[:1]
        first[i] = np.where(dead.any(0), dead.argmax(0), -1)
    assert saw.all() and not (first == 0).any()
    return first


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    data = state(d)
    first = future(d, data)
    np.savez_compressed(OUT / "fusefield-local.npz", **data)
    np.savez_compressed(OUT / "fuselabel-local.npz", r=data["r"], tick=data["tick"], first=first)
    rows = []
    for split, use in (("core", data["r"] < n), ("extra", data["r"] >= n)):
        pairs = data["wall"][use, :, :5][:, 5:] | data["wall"][use, :5, 5:].transpose(0, 2, 1)
        smoke = data["smoke"][use, 5:, :5] | data["smoke"][use, :5, 5:].transpose(0, 2, 1)
        for delay in (2, 5, 10):
            killed = (first[use] > 0) & (first[use] <= delay * 64)
            t = killed[:, :5].sum(1)
            ct = killed[:, 5:].sum(1)
            rows.append(
                dict(
                    split=split,
                    seconds=delay,
                    n=use.sum(),
                    players=data["live"][use].sum(),
                    miss=data["miss"][use].sum(),
                    raw_ray=pairs.any((1, 2)).sum(),
                    smoke_ray=(pairs & smoke).any((1, 2)).sum(),
                    t_deaths=t.sum(),
                    ct_deaths=ct.sum(),
                    both_down=((t > 0) & (ct > 0)).sum(),
                    multiple=(t + ct > 1).sum(),
                    first=(t + ct > 0).sum(),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "fusefield.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
