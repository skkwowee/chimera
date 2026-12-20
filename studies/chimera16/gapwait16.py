"""Window-level spectator diagnostic. Discharge +1..63 fails even if later damage.
Use latest step per living emitter ages 0..31, prior bin as timing control.
Radius uses interpolated enemy XYZ without masking/walls or receipt claims.
Mover means >=50 XY units in half a second. Utility requires an otherwise
open in-field enemy ray. Repeated windows, descriptive contrasts only.
"""

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from history16 import OUT, development, load_forecasts


def main():
    d = load_forecasts()[0]
    h = development()[1]
    r = np.load(OUT / "gaprace-teams-local.npz")["r"]
    assert len(r) == 8854 and max(r) < len(d)
    live = h[r, -1, :, 5] > 0
    side = np.arange(10) // 5
    pair = live[:, :, None] & live[:, None, :] & (side[:, None] != side)
    x = h[r, -1, :, :3]
    dist = np.where(pair, np.linalg.norm(x[:, None] - x[:, :, None], axis=-1), np.inf).min((1, 2))
    movers = (live & (np.linalg.norm(x[:, :, :2] - h[r, -2, :, :2], axis=-1) >= 50)).sum(1)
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
    mover = np.minimum(movers, 4).astype(str)
    proximity = np.digitize(dist, [500, 1000, 1500]).astype(str)
    reachclass = np.select([now, emit.any(1)], ["in", "out"], default="none")

    def cross(*keys):
        return np.array(["/".join(q) for q in zip(*keys)])

    axes = dict(
        all=np.repeat("all", len(r)),
        side=which(emit),
        in_range_side=which(hit),
        range=reachclass,
        emit_reach=cross(which(emit), reachclass),
        sources=np.minimum(hit.sum(1), 3),
        movers4plus=mover,
        timing=np.select([old & now, old, now], ["both", "prior", "recent"], default="none"),
        utility=tier,
        utility_range=cross(tier, reachclass),
        movement_range=cross(mover, reachclass),
        proximity_range=cross(proximity, reachclass),
    )
    rows = []
    for axis, key in axes.items():
        for group in np.unique(key):
            m = key == group
            k = m & ok
            rows.append(
                dict(
                    axis=axis,
                    group=group,
                    windows=m.sum(),
                    rounds=np.unique(rd[m]).size,
                    series=d.series.iloc[r[m]].nunique(),
                    short=(stop[m] < 192).sum(),
                    early=early[m].sum(),
                    any_damage=(hurt[m] <= 192).sum(),
                    delayed=k.sum(),
                    rate=ok[m].mean(),
                    median_shot_s=np.median(shot[k]) / 64 if k.any() else np.nan,
                    median_damage_s=np.median(hurt[k]) / 64 if k.any() else np.nan,
                )
            )
    out = pd.DataFrame(rows)
    assert (out.groupby("axis").windows.sum() == 8854).all()
    out.to_csv(OUT / "gapwait.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
