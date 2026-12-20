"""Historical sight partitions of formfire's early quiet-damage CT cohort.
Eight prior half-second samples end strictly before the selected latest
discharge. Other CTs include everyone alive at each sample. Shared target
means sight of the same T at any prior samples, not necessarily together.
Rays estimate geometric opportunity only and can miss intervening contact.
"""

import numpy as np
import pandas as pd
from formcontext16 import contexts
from formfire16 import groups
from history16 import OUT, development, load_forecasts
from order16 import weights


def main():
    d = load_forecasts()[0]
    h = development()[1]
    active, axes = contexts(d, h)
    ct = np.flatnonzero(active & (axes["living_fire_05s"] == "CT"))
    r = ct[groups(h, ct, axes)["early_no_loss_no_sight"]]
    assert len(r) == 251
    age = np.load(OUT / "fireclock-local.npz")["age"][r]
    fire = (h[r, -1, :, 5] > 0) & (age >= 0) & (age < 32)
    j = np.where(fire, age, 999).argmin(1)
    assert (j >= 5).all()
    i = np.arange(len(r))
    live = h[r, -9:, :, 5] > 0
    rays = np.load(OUT / "pastview-local.npz")["possible"][r] & live[:, :, :, None] & live[:, :, None, :]
    out = rays[:, :, 5:, :5]
    incoming = rays[:, :, :5, 5:].swapaxes(2, 3)
    own = out[i, :, j - 5]
    back = incoming[i, :, j - 5]
    assert not (own[:, -1] | back[:, -1]).any()
    other = np.arange(5)[None, None, :, None] != (j - 5)[:, None, None, None]
    mate = (out & other).any(2)
    exposed = (incoming & other).any(2)
    quiet = live[:, -1, 5:] & ~np.load(OUT / "fireclock-local.npz")["counts"][r, -2:, 5:].any(1)
    quietview = (out & quiet[:, None, :, None]).any(2)

    def prior(x):
        return x[:, :-1].any((1, 2))

    def pair(a, b):
        return np.select([a & b, a, b], ["both", "shooter", "teammate"], default="none")

    visibility = (out | incoming).any((2, 3))
    bands = dict(
        all=np.repeat("early", len(r)),
        prior_out=pair(prior(own), prior(mate)),
        prior_in=pair(prior(back), prior(exposed)),
        prior_either=pair(prior(own | back), prior(mate | exposed)),
        quiet_ally_prior=prior(quietview),
        quiet_ally_now=quietview[:, -1].any(1),
        shared_prior=(own[:, :-1].any(1) & mate[:, :-1].any(1)).any(1),
        shared_simultaneous=prior(own & mate),
        any_contact=visibility.any(1),
        latest=np.select(
            [visibility[:, -1], visibility[:, -3:-1].any(1), visibility[:, :-3].any(1)],
            ["now", "prior_1s", "older"],
            default="none",
        ),
    )
    bands["current_teammate"] = np.select(
        [mate[:, -1].any(1) & exposed[:, -1].any(1), mate[:, -1].any(1), exposed[:, -1].any(1)],
        ["both", "sees", "seen"],
        default="none",
    )
    w = weights(d)[r]
    y = d.win.to_numpy()[r]
    series = d.series.to_numpy()[r]
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    ref = pd.read_csv(OUT / "formfire.csv").query("axis=='early_no_loss_no_sight' and group=='True'")
    rows = []
    for split in ("teams", "maps"):
        p = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"][r]
        v = np.load(OUT / f"formwin-{split}-local.npz")
        q = np.clip(p + 0.5 * (v["ray2000"][r] - v["state"][r]), 0, 1)
        gain = (y - p) ** 2 - (y - q) ** 2
        total = ref.loc[ref.split == split, "contribution"].item()
        for axis, b in bands.items():
            subtotal = 0
            for group in np.unique(b):
                a = b == group
                mass = w[a].sum()
                u = w[a] / mass
                by = pd.Series(w[a] * gain[a]).groupby(series[a]).sum()
                subtotal += by.sum()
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
                        local_gain=u @ gain[a],
                        contribution=by.sum(),
                    )
                )
            np.testing.assert_allclose(subtotal, total, rtol=0, atol=1e-12)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "formprior.csv", index=False)
    print(
        table.query("split=='maps'")[["axis", "group", "windows", "positive_series", "contribution"]]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
