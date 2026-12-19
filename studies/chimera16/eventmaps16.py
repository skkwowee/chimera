"""Development-only eventmix audit on cached window-fit probabilities.

Half of full minus no_events added to incumbent. The count sensitivity
substitutes eventowner's live-emitter count fit for full. These are refit
differences and can shift inactive rows. Activity is any surviving player's
step or gun discharge at lags 0..127 ticks. Keep global weights and report
both within-slice mean gain and contribution to pooled Brier improvement.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import weights


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    d, h, _, _ = development()
    for field in ["map", "series", "win", "seconds"]:
        np.testing.assert_array_equal(d[field][:n], dev[field])
    w = weights(dev)
    y = dev.win.to_numpy()
    pre = h[:n, -1, 0, 13] == 0
    live = h[:n, -1, :, 5] > 0
    fire = (np.load(OUT / "fireclock-local.npz")["counts"][:n].any(1) & live).any(1)
    with np.load(OUT / "demosound-local.npz") as z:
        step = (z["events"][:n, -4:, :, 1, 0].any(1) & live).any(1)
        covered = z["available"][:n]
    maps = dev["map"].to_numpy()
    series = dev.series.to_numpy()
    regions = {"all": np.ones(n, bool), "outside_mirage": maps != "mirage"}
    regions.update({name: maps == name for name in np.unique(maps)})
    assert "mirage" in regions
    groups = {"all": np.ones(n, bool), "pre": pre, "post": ~pre, "uncovered": pre & ~covered}
    for name, k in [("none", ~fire & ~step), ("step", ~fire & step), ("shot", fire & ~step), ("both", fire & step)]:
        groups[name] = pre & covered & k
    check = pd.read_csv(OUT / "eventmix.csv")
    rows = []
    for split in ["teams", "maps"]:
        ref = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"]
        with np.load(OUT / f"prefixdrop-{split}-local.npz") as raw:
            original = raw["full"][0]
            none = raw["no_events"][0]
        with np.load(OUT / f"eventowner-{split}-local.npz") as z:
            np.testing.assert_array_equal(original, z["original"][0])
            np.testing.assert_array_equal(none, z["none"][0])
            counts = z["counts"][0]
        ref_loss = (ref - y) ** 2
        gain = ref_loss - (np.clip(ref + 0.5 * (original - none), 0, 1) - y) ** 2
        control = ref_loss - (np.clip(ref + 0.5 * (counts - none), 0, 1) - y) ** 2
        expected = check.query(
            "split==@split and reference=='incumbent' and fit=='window' and ablation=='no_events'"
        ).gain.item()
        np.testing.assert_allclose(w @ gain, expected, rtol=0, atol=1e-10)
        assert not gain[~pre].any()
        for region, area in regions.items():
            for label, mask in groups.items():
                m = mask & area
                if not m.any():
                    continue
                s = pd.Series(w[m] * gain[m]).groupby(series[m]).sum()
                mass = w[m].sum()
                rows.append(
                    dict(
                        split=split,
                        region=region,
                        activity=label,
                        windows=m.sum(),
                        mass=mass,
                        series=len(s),
                        positive=(s > 0).sum(),
                        gain=s.sum() / mass,
                        contribution=s.sum(),
                        counts_gain=w[m] @ control[m] / mass,
                        vs_counts=w[m] @ (gain[m] - control[m]) / mass,
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "eventmaps.csv", index=False, float_format="%.10f")
    print(df[(df.region.isin(["mirage", "outside_mirage"])) | (df.activity == "all")].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
