"""Fixed gapyaw16 lag1 ten-second update by freeze-end equipment.
Held inventory value per player, not spend. Regulation opening rounds
1/13 as pistol proxy with observed gear sanity check. Both-equipped uses
>=3500 average each side. No weapon-class inference. Contributions retain
all-window denominator. CIs resample 16 series at fixed predictions.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from gapyaw16 import geometry
from history16 import OUT, development, load_forecasts
from order16 import weights


def main():
    d = load_forecasts()[0]
    h = development()[1]
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    sec = d.seconds.to_numpy()
    r = np.load(OUT / "gaptimely-maps-local.npz")["r"]
    first = r[choose(rd[r], sec[r], np.ones(len(r), bool))]
    assert len(first) == 772
    source = np.full(rd.max() + 1, -1)
    source[rd[first]] = np.arange(len(first))
    origin = source[rd]
    age = sec - sec[first[origin]]
    use = (origin >= 0) & (age >= 0) & (age <= 10)
    assert use.sum() == 2308
    bank = geometry(h[first])
    y = d.win.to_numpy()
    w = weights(d)
    rows = []
    buy = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[: len(d), 0]
    assert (buy[:, :, 0] > 0).all()
    t, c = buy[:, :, 2].reshape(-1, 2, 5).mean(2).T
    adv = t - c
    pistol = np.isin(d["round"].to_numpy(), [1, 13])
    print("opening max average gear", np.maximum(t, c)[pistol].max())
    tiers = np.select(
        [pistol, (t >= 3500) & (c >= 3500), (t >= 3500), (c >= 3500)],
        ["opening", "both_equipped", "T_equipped", "CT_equipped"],
        default="other",
    )
    sides = np.select([adv >= 1000, adv <= -1000], ["T", "CT"], default="close")
    g = pd.factorize(d.series)[0]
    boot = np.random.default_rng(16).multinomial(16, np.ones(16) / 16, size=5000)
    denom = boot @ np.bincount(g, weights=w)
    reference = pd.read_csv(OUT / "gapyaw.csv").query("model=='lag1'").set_index("split")
    for split in ["teams", "maps"]:
        ref = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"].astype(float)
        gain = {}
        for name in ["actual", "lag1"]:
            p = ref.copy()
            p[use] = np.clip(ref[use] + 0.1 * bank[name][origin[use]], 0, 1)
            gain[name] = (ref - y) ** 2 - (p - y) ** 2
        np.testing.assert_allclose(w @ gain["lag1"], reference.loc[split, "gain"], atol=1e-9)
        for axis, values in dict(
            all=np.repeat("all", len(d)),
            tier=tiers,
            advantage=sides,
            opening=np.where(pistol, "opening", "other"),
            cross=np.char.add(np.char.add(tiers, "_"), sides),
        ).items():
            for group in np.unique(values[use]):
                m = use & (values == group)
                a = np.bincount(g, weights=w * m * gain["lag1"])
                b = np.bincount(g, weights=w * m * gain["actual"])
                low, high = np.quantile(boot @ a / denom, [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        axis=axis,
                        group=group,
                        windows=m.sum(),
                        rounds=np.unique(rd[m]).size,
                        series=d.series.iloc[m].nunique(),
                        t_mean=t[m].mean(),
                        ct_mean=c[m].mean(),
                        residual=np.average(y[m] - ref[m], weights=w[m]),
                        signal=np.average(bank["lag1"][origin[m]], weights=w[m]),
                        gain=a.sum(),
                        low=low,
                        high=high,
                        local=a.sum() / w[m].sum(),
                        positive=(a > 0).sum(),
                        vs_current=a.sum() - b.sum(),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapbuy.csv", index=False)
    print(out.query("axis!='cross'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
