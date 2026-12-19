"""T calibration when CT leads freeze-end gear by >=1000 per player.

Preplant equal survivor counts at each mark. Reweight each subset equally
by series and round. Fixed 40/60 cohort is retrospective only. Positive
gap means more T wins than forecast. Series intervals omit selection.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import weights
from weightbuy16 import gear


def main():
    d = load_forecasts()[0]
    n = len(d)
    x = development()[1][:n, -1]
    f = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[:n, 0]
    ok = (gear(f[:, :, 0], f[:, :, 2])[0] <= -1000) & gear(x[:, :, 5], x[:, :, 7])[1] & (x[:, 0, 13] == 0)
    keys = ["series", "demo", "round"]
    t = d.seconds.to_numpy()
    idx = pd.MultiIndex.from_frame(d[keys])
    common = idx.isin(idx[ok & (t == 40)].intersection(idx[ok & (t == 60)]))
    assert not d.duplicated(keys + ["seconds"]).any()
    cuts = {str(v): ok & (t == v) for v in np.unique(t[ok & (t >= 40) & (t < 80)])}
    cuts.update({f"both_{v}": common & ok & (t == v) for v in [40, 60]})
    for a, b in [(40, 60), (60, 80), (40, 80)]:
        cuts[f"pool_{a}_{b - 1}"] = ok & (t >= a) & (t < b)
    y = d.win.to_numpy()
    w = weights(d)
    check = pd.read_csv(OUT / "freezemix.csv")
    rows = []
    for split in ("teams", "maps"):
        pred = {"incumbent": np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"]}
        patch = np.load(OUT / f"phasepatch-{split}-local.npz")
        raw = np.load(OUT / f"freezescore-{split}-local.npz")
        shift = 0.5 * (raw["freeze_weapons"] - raw["both"])
        for name in ("clock", "combined"):
            pred[name] = patch[name]
            mix = np.clip(pred[name] + shift, 0, 1)
            expected = check.query(
                "split==@split and reference==@name and control=='both' and model=='freeze_weapons'"
            ).brier.iloc[0]
            np.testing.assert_allclose(w @ ((mix - y) ** 2), expected, rtol=0, atol=1e-10)
            pred["freeze_" + name] = mix
        for cut, mask in cuts.items():
            s = d[mask]
            ww = weights(s)
            for name, p in pred.items():
                err = y[mask] - p[mask]
                group = s[keys].assign(gap=err).groupby(keys).gap.mean()
                g = group.groupby(level=0).mean().to_numpy()
                np.testing.assert_allclose(g.mean(), ww @ err)
                boot = np.random.default_rng(16).choice(g, (5000, len(g))).mean(1)
                low, high = np.quantile(boot, [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        cut=cut,
                        model=name,
                        windows=len(s),
                        rounds=len(group),
                        series=len(g),
                        t_win=ww @ y[mask],
                        forecast=ww @ p[mask],
                        gap=g.mean(),
                        lower=low,
                        upper=high,
                        under_series=(g > 0).sum(),
                        brier=ww @ (err**2),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "parityrefs.csv", index=False)


if __name__ == "__main__":
    main()
