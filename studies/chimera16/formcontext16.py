"""Descriptive development attribution of the frozen active-only half adjustment.

Every axis partitions the same active windows. Contributions sum within
an axis to the all-window Brier gain, never across axes. Keep original
weights. Small cells and repeated rounds make subgroup comparisons noisy.
These overlapping replay contexts cannot identify causes or justify gating.
Carrier and shooters are alive at cutoff. Fire spans 0..31 ticks, quiet
means no own fire or HP loss over one second. Active slots are quiet with
a living firing teammate. Damage includes any HP loss, including utility.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import weights


def contexts(dev, h):
    n = len(dev)
    hp = h[:n, -1, :, 5]
    prev = h[:n, -3, :, 5]
    live = hp > 0
    fire = np.load(OUT / "fireclock-local.npz")["counts"][:n, -2:] > 0
    shooter = live & fire[:, -1]
    quiet = live & ~fire.any(1) & (prev == hp)

    def sides(x):
        return x.reshape(n, 2, 5).sum(2)

    shooting = sides(shooter) > 0
    focal = quiet & np.repeat(shooting, 5, axis=1)
    with np.load(OUT / "focuswall-local.npz") as cache:
        r, j = cache["r"], cache["j"]
        np.testing.assert_array_equal([r[r < n], j[r < n]], np.where(focal))
    count = sides(focal)
    active = (count.sum(1) > 0) & (h[:n, -1, 0, 13] == 0)
    assert active.sum() == 1888
    c4 = (np.load(OUT / "inventory-local.npy", mmap_mode="r")[:n, -1, :, 0] > 0) & live
    assert not c4[active, 5:].any() and (c4[active].sum(1) <= 1).all()

    def carrier(mask):
        return (c4 & mask).any(1)

    role = np.select([carrier(shooter), carrier(quiet), carrier(live)], ["shooting", "quiet", "other"], default="none")
    hp_loss = (prev > hp).any(1)
    death = ((prev > 0) & ~live).any(1)
    assert not (death & ~hp_loss).any()
    alive = sides(live)
    seconds = dev.seconds.to_numpy()

    def engagement(pair):
        return np.select([pair.all(1), pair[:, 0], pair[:, 1]], ["both", "T", "CT"], default="neither")

    axes = dict(
        all=np.repeat("active", n),
        carrier=role,
        living_fire_05s=engagement(shooting),
        active_sides=engagement(count > 0),
        damage_1s=np.select([death, hp_loss], ["death", "loss_without_death"], default="no_loss"),
        seconds=np.select([seconds < 40, seconds < 80], ["under40", "40_79"], default="80plus"),
        quiet_slots=quiet.sum(1),
        active_quiet_slots=focal.sum(1),
        alive=np.select([alive[:, 0] > alive[:, 1], alive[:, 0] < alive[:, 1]], ["T_more", "CT_more"], default="equal"),
        map=dev["map"].to_numpy(),
    )
    return active, axes


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    active, axes = contexts(dev, development()[1])
    w = weights(dev)
    y = dev.win.to_numpy()
    rd = dev.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    series = dev.series.to_numpy()
    expected = pd.read_csv(OUT / "formtransfer.csv").query(
        "reference=='incumbent' and model=='ray2000' and control=='state' and scope=='active'"
    )
    rows = []
    for split in ("teams", "maps"):
        p = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"]
        with np.load(OUT / f"formwin-{split}-local.npz") as v:
            q = np.clip(p + np.where(active, 0.5 * (v["ray2000"] - v["state"]), 0), 0, 1)
        assert p.shape == (n,)
        loss = (y - p) ** 2
        gain = loss - (y - q) ** 2
        total = expected.loc[expected.split == split, "gain"].item()
        for axis, bands in axes.items():
            parts = []
            for group in np.unique(bands[active]):
                a = active & (bands == group)
                mass = w[a].sum()
                contribution = w[a] @ gain[a]
                parts.append(contribution)
                u = w[a] / mass
                by = pd.Series(w[a] * gain[a]).groupby(series[a]).sum()
                rows.append(
                    dict(
                        split=split,
                        axis=axis,
                        group=group,
                        windows=a.sum(),
                        rounds=np.unique(rd[a]).size,
                        series=len(by),
                        positive_series=(by > 0).sum(),
                        mass=mass,
                        base_brier=u @ loss[a],
                        local_gain=contribution / mass,
                        contribution=contribution,
                        without_group=total - contribution,
                        t_shift=u @ (q - p)[a],
                        mean_abs_shift=u @ np.abs(q - p)[a],
                    )
                )
            np.testing.assert_allclose(sum(parts), total, rtol=0, atol=1e-12)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "formcontext.csv", index=False)
    print(
        out.query("split=='maps'")[
            ["axis", "group", "windows", "rounds", "series", "positive_series", "local_gain", "contribution"]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
