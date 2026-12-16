"""Which event-free forecast changes carry information about the winner?"""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from revision15 import windows
from revisionevents15 import strata
from swing15 import DEST, load_forecasts, weights


def movers(h):
    # Each player's net displacement over five seconds in 3D.
    active = (h[:, -1, :, 5] > 0).reshape(-1, 2, 5)
    delta = (h[:, -1, :, :3] - h[:, 6, :, :3]).reshape(-1, 2, 5, 3) * active[..., None]
    travel = np.linalg.norm(delta, axis=-1)
    moving = travel >= 400
    count = moving.sum(2)
    vector = np.linalg.norm((delta * moving[..., None]).sum(2), axis=-1)
    alignment = vector / (travel * moving).sum(2).clip(min=1)
    coordinated = (count >= 2) & (alignment >= 0.8)
    return moving.sum((1, 2)), coordinated


def groups_for(d, h, prev, groups):
    flags = np.load(DEST / "observed_local.npy", mmap_mode="r")[: len(d)]
    clear = groups["stable"] & strata(h, flags, groups)["none"]
    length = np.zeros(len(d), int)
    for i in np.argsort(d.seconds.to_numpy()):
        if clear[i]:
            assert prev[i] >= 0
            length[i] = length[prev[i]] + 1
    count, together = movers(h)
    other = movers(h[:, :, [3, 1, 4, 0, 2, 8, 5, 9, 6, 7]])
    np.testing.assert_array_equal(other[0], count)
    np.testing.assert_array_equal(other[1], together)
    return clear, dict(
        duration=np.where(length <= 1, "first", "later"),
        displacement=np.select([count == 0, count == 1], ["none", "one"], "multiple"),
        alignment=np.select([together.all(1), together[:, 0], together[:, 1]], ["both", "t", "ct"], "neither"),
        clock=np.select([d.seconds.to_numpy() <= 20, d.seconds.to_numpy() <= 50], ["early", "middle"], "late"),
    )


def main():
    from features14 import development

    d, _, m = load_forecasts()
    _, h, _, _ = development()
    h = h[: len(d)]
    prev, groups = windows(d, h)
    clear, factors = groups_for(d, h, prev, groups)
    forecasts = {"candidate": m["candidate"]["win"][:, 1]}
    for key in ("steady", "steadymaps"):
        forecasts[key] = np.load(DEST / f"{key}-stable.npy").mean(0)
    rows = []
    for label, mask in [("ten", groups["quiet"]), ("reduced", clear & ~groups["ten"])]:
        frame = d[mask]
        w = weights(frame)
        y = frame.win.to_numpy()
        for name, p in forecasts.items():
            now = p[mask]
            old = p[prev[mask]]
            gain = (old - y) ** 2 - (now - y) ** 2
            for factor, z in factors.items():
                total = 0
                for category in np.unique(z[mask]):
                    use = z[mask] == category
                    mass = w @ use
                    delta = gain * use
                    total += w @ delta
                    rows.append(
                        dict(
                            roster=label,
                            model=name,
                            factor=factor,
                            category=category,
                            windows=use.sum(),
                            series=frame[use].series.nunique(),
                            mass=mass,
                            conditional=w @ delta / mass,
                            energy=w @ (use * (old - now) ** 2) / mass,
                            **interval(frame, w, delta),
                        )
                    )
                np.testing.assert_allclose(total, w @ gain, atol=1e-12)
    table = pd.DataFrame(rows)
    print(table[table.model == "candidate"].round(6).to_string(index=False))
    table.to_csv(DEST / "revisionmotion.csv", index=False)


if __name__ == "__main__":
    main()
