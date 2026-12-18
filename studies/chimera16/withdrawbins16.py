"""Net movement of surviving defenders over two full postplant seconds.

Use straight-line 3D distance to the recorded planter position. Compare
median progress and progress of the defender currently closest by route.
Movement away may reflect a reposition, not a decision to save.
"""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts


def main():
    dev = load_forecasts()[0]
    h = development()[1]
    nav = np.load(OUT / "approachray-local.npz")
    planted = nav["ix"]
    active = np.load(DEST / "observed_local.npy", mmap_mode="r")[:, -1, 5:, 3] > 0
    ct = h[:, -1, 5:, 5] > 0
    keep = (planted < len(dev)) & (ct[planted].sum(1) >= 2) & ~active[planted].any(1)
    ix = planted[keep]
    assert len(ix) == 1131
    live = ct[ix]
    clock = np.load(DEST / "clock_local.npy")[ix]
    elapsed = clock[:, 0]
    enough = elapsed >= 2
    np.testing.assert_array_equal(enough, h[ix, -5, 0, 13] > 0)
    pos = h[ix, -5::4, 5:, :3]
    distance = np.linalg.norm(pos - clock[:, None, None, 1:], axis=3)
    delta = distance[:, 0] - distance[:, 1]
    median = np.nanmedian(np.where(live, delta, np.nan), axis=1)
    cost = np.where(live, nav["length"][keep], np.inf)
    lead = delta[np.arange(len(ix)), cost.argmin(1)]
    counts = live.sum(1) - (h[ix, -1, :5, 5] > 0).sum(1)
    starts = np.load(OUT / "defusestart-local.npy")[ix] > 0
    assert not starts[~live].any()
    win = dev.win.to_numpy()[ix]
    rows = []
    for key, progress in [("median", median), ("nearest", lead)]:
        motion = np.select(
            [~enough, progress >= 100, progress <= -100], ["short", "close", "withdraw"], default="little"
        )
        for balance, b in [
            ("all", live.any(1)),
            ("equal", counts == 0),
            ("ct_more", counts > 0),
            ("ct_less", counts < 0),
        ]:
            for label, c in [
                ("all", elapsed >= 0),
                ("0_10", elapsed < 10),
                ("10_20", (elapsed >= 10) & (elapsed < 20)),
                ("20_plus", elapsed >= 20),
            ]:
                for group in ["all", "short", "close", "little", "withdraw"]:
                    use = b & c
                    if group != "all":
                        use &= motion == group
                    if not use.any():
                        continue
                    rows.append(
                        dict(
                            model=key,
                            balance=balance,
                            elapsed=label,
                            motion=group,
                            windows=use.sum(),
                            series=dev.series.iloc[ix[use]].nunique(),
                            elapsed_mean=elapsed[use].mean(),
                            nearest_route=cost.min(1)[use].mean(),
                            ct_count=live.sum(1)[use].mean(),
                            starts=starts.any(1)[use].sum(),
                            starting_players=starts[use].sum(),
                            t_wins=win[use].sum(),
                            t_rate=win[use].mean(),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "withdrawbins.csv", index=False)
    print(out[(out.model == "median") & (out.balance == "equal")].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
