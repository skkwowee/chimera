"""Descriptive CT-only firing breakdown of the frozen active half transfer.

Choose the living CT with the latest shot, lowest slot on ties. Weapon
uses only an exact-tick matched bullet item code. Held inventory is a
separate proxy. Visibility and utility are cutoff estimates, not observed
perception or target identity. Smoke requires an otherwise open enemy ray
in the shooter's estimated viewport. Stationary means <=10 horizontal units
of net movement over half a second. No loss covers all players over 1s.
Groups overlap across axes and should not be used to tune the adjustment.
"""

import numpy as np
import pandas as pd
from formcontext16 import contexts
from history16 import OUT, development, load_forecasts
from order16 import weights


def groups(h, r, axes):
    x = h[r, -1]
    live = x[:, :, 5] > 0
    age = np.load(OUT / "fireclock-local.npz")["age"][r]
    firing = live & (age >= 0) & (age < 32)
    assert firing[:, 5:].any(1).all() and not firing[:, :5].any()
    j = np.where(firing, age, 999).argmin(1)
    i = np.arange(len(r))
    raw = np.load(OUT / "bulletpose-local.npy", mmap_mode="r")[r, j]
    weapon = np.where(raw[:, 0] == age[i, j] + 1, raw[:, 11], -1)
    item = np.select(
        [weapon <= 0, weapon == 9, np.isin(weapon, [16, 60]), weapon == 7],
        ["unknown", "awp", "m4", "ak"],
        default="other",
    )
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, -1, j]
    inventory = np.select([inv[:, 6] > 0, inv[:, 8:10].any(1), inv[:, 7] > 0], ["awp", "m4", "ak"], default="other")
    with np.load(OUT / "pastview-local.npz") as z:
        possible = z["possible"]
        sees = possible[r, -1, j, :5].any(1)
        seen = possible[r, -1, :5, j].any(1)
        flash = z["flash"][r, -1, j] > 0
        rays = np.load(OUT / "sight-local.npy", mmap_mode="r")[r, -1, j, :5].any(-1)
        smoke = (z["smoke"][r, -1, j, :5] & z["view"][r, -1, j, :5] & rays & live[:, :5]).any(1)
    step = np.linalg.norm(x[i, j, :2] - h[r, -2, j, :2], axis=1)
    no_loss = axes["damage_1s"][r] == "no_loss"
    quiet = ~(sees | seen) & no_loss
    return dict(
        all=np.repeat("CT", len(r)),
        shot_item=item,
        inventory=inventory,
        utility=np.select([flash & smoke, flash, smoke], ["both", "flash", "smoke"], default="neither"),
        carries_utility=inv[:, 1:6].any(1),
        no_hp_loss=no_loss,
        visibility=np.select([sees & seen, sees, seen], ["mutual", "sees", "seen"], default="neither"),
        movement=np.where(step <= 10, "stationary", "moving"),
        seconds=axes["seconds"][r],
        single_shooter=firing.sum(1) == 1,
        no_loss_no_sight=quiet,
        early_no_loss_no_sight=quiet & (axes["seconds"][r] == "under40"),
    )


def main():
    dev = load_forecasts()[0]
    h = development()[1]
    active, axes = contexts(dev, h)
    r = np.flatnonzero(active & (axes["living_fire_05s"] == "CT"))
    assert len(r) == 802
    bands = groups(h, r, axes)
    w = weights(dev)[r]
    y = dev.win.to_numpy()[r]
    rd = dev.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    series = dev.series.to_numpy()[r]
    ref = pd.read_csv(OUT / "formcontext.csv").query("axis=='living_fire_05s' and group=='CT'")
    rows = []
    for split in ("teams", "maps"):
        p = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"][r]
        with np.load(OUT / f"formwin-{split}-local.npz") as v:
            q = np.clip(p + 0.5 * (v["ray2000"][r] - v["state"][r]), 0, 1)
        gain = (y - p) ** 2 - (y - q) ** 2
        total = ref.loc[ref.split == split, "contribution"].item()
        for axis, b in bands.items():
            parts = []
            for group in np.unique(b):
                a = b == group
                mass = w[a].sum()
                u = w[a] / mass
                contribution = w[a] @ gain[a]
                parts.append(contribution)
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
                        t_win=u @ y[a],
                        forecast=u @ p[a],
                        t_shift=u @ (q - p)[a],
                        abs_shift=u @ np.abs(q - p)[a],
                        local_gain=contribution / mass,
                        contribution=contribution,
                    )
                )
            np.testing.assert_allclose(sum(parts), total, rtol=0, atol=1e-12)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "formfire.csv", index=False)
    print(
        out.query("split=='maps'")[["axis", "group", "windows", "positive_series", "local_gain", "contribution"]]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
