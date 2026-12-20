"""First short_gate >=.20 either-side calls, no retries. Exploratory strata only.
Smoke/flash require an otherwise open in-field ray, potentially to different
enemies. Step radius interpolates opposing listeners at latest demo emission
per living source in each half second. Neither sight nor hearing is confirmed.
Each filter suppresses alerts after choosing the first qualifying call.
"""

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from gapcall16 import choose
from history16 import OUT, development, load_forecasts


def main():
    d = load_forecasts()[0]
    h = development()[1]
    r = np.load(OUT / "gaprace-teams-local.npz")["r"]
    assert len(r) == 8854 and max(r) < len(d)
    live = h[r, -1, :, 5] > 0
    side = np.arange(10) // 5
    pair = live[:, :, None] & live[:, None, :] & (side[:, None] != side)
    z = np.load(OUT / "pastview-local.npz")
    field = pair & np.load(OUT / "sight-local.npy", mmap_mode="r")[r, -1].any(-1) & z["view"][r, -1]
    smoke = field & z["smoke"][r, -1]
    flash = field & (z["flash"][r, -1, :, None] > 0)
    visible = (field & ~(smoke | flash)).any((1, 2))
    np.testing.assert_array_equal(visible, (pair & z["possible"][r, -1]).any((1, 2)))
    tier = np.select(
        [visible, smoke.any((1, 2)), flash.any((1, 2))], ["visible", "smoke_or_both", "flash_only"], default="no_field"
    )
    a = np.load(OUT / "demosound-local.npz")
    assert a["available"][r].all()
    events = a["events"][r, :, :, 1]

    def reach(t):
        e = events[:, t]
        emit = live & (e[..., 0] > 0)
        w = e[..., 1, None, None] / 32
        pos = h[r, t, None, :, :3] * (1 - w) + h[r, t - 1, None, :, :3] * w
        distance = np.linalg.norm(pos - e[:, :, None, 3:], axis=-1)
        inside = pair & emit[:, :, None] & (distance <= e[..., 2, None])
        return emit, inside.any(2)

    emit, hit = reach(-1)
    old = reach(-2)[1].any(1)
    now = hit.any(1)

    def which(y):
        return np.array(["none", "T", "CT", "both"])[y[:, :5].any(1) + 2 * y[:, 5:].any(1)]

    stop = round_limits(d)[r]
    f = np.load(OUT / "nextfire-local.npy", mmap_mode="r")[r]
    g = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]
    assert (f <= stop[:, None]).all() and (g <= stop[:, None, None]).all()
    shot = np.where(f > 0, f, 193).min(1)
    hurt = np.where(g > 0, g, 321).min((1, 2))
    early = shot < 64
    ok = (hurt >= 64) & (hurt <= 192) & ~early
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    reachclass = np.select([now, emit.any(1)], ["in", "out"], default="none")
    assert ok.sum() == 771
    smoke, flash = smoke.any((1, 2)), flash.any((1, 2))
    groups = dict(
        all=r >= 0,
        visible=visible,
        no_visible=~visible,
        smoke=smoke,
        no_smoke=~smoke,
        flash=flash,
        no_flash=~flash,
        no_field=tier == "no_field",
        blocked=~visible & (smoke | flash),
        in_range=now,
        outside=reachclass == "out",
        no_steps=reachclass == "none",
        no_reach=~now,
        persistent=old & now,
        new=now & ~old,
        mutual=which(hit) == "both",
        multiple=hit.sum(1) >= 2,
        no_field_reach=(tier == "no_field") & now,
        smoke_hidden_reach=(tier == "smoke_or_both") & now,
        smoke_hidden_no_reach=(tier == "smoke_or_both") & ~now,
    )
    series = d.series.to_numpy()[r]
    rows = []
    ref = (
        pd.read_csv(OUT / "gaplong.csv")
        .query("task=='either' and model=='short_gate' and level==.20")
        .set_index("split")
    )
    for split in ("teams", "maps"):
        z = np.load(OUT / f"gaplong-{split}-either-local.npz")
        np.testing.assert_array_equal(z["r"], r)
        p = z["short_gate"].ravel()
        idx = choose(rd, d.seconds.to_numpy()[r], p >= 0.20)
        base = np.isin(np.arange(len(r)), idx)
        assert (base.sum(), ok[base].sum(), early[base].sum()) == tuple(ref.loc[split, ["calls", "hits", "early"]])
        for label, mask in groups.items():
            a = base & mask
            if not a.any():
                continue
            by = []
            for s in np.unique(series[base]):
                keep = base & (series != s)
                if (keep & mask).any():
                    by.append(ok[keep & mask].mean() - ok[keep].mean())
            hitmask = a & ok
            earlymiss = a & early
            latefire = a & ~early & ~ok & (shot <= 192)
            silent = a & (shot > 192)
            assert (hitmask | earlymiss | latefire | silent).sum() == a.sum()
            rows.append(
                dict(
                    split=split,
                    group=label,
                    calls=a.sum(),
                    series=np.unique(series[a]).size,
                    hits=hitmask.sum(),
                    false_alerts=(a & ~ok).sum(),
                    early=earlymiss.sum(),
                    early_damage=(earlymiss & (hurt <= 192)).sum(),
                    late_miss=latefire.sum(),
                    silent=silent.sum(),
                    rate=ok[a].mean(),
                    forecast=p[a].mean(),
                    gain=ok[a].mean() - ok[base].mean(),
                    drop_series_min=min(by),
                    drop_series_max=max(by),
                    hit_retention=hitmask.sum() / ok[base].sum(),
                    lead=np.median(shot[hitmask]) / 64 if hitmask.any() else np.nan,
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapfalse.csv", index=False)
    print(
        out[["split", "group", "calls", "hits", "early", "late_miss", "silent", "rate", "forecast", "drop_series_min"]]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
