"""Frozen quiet forward lane forecasts, scored development only.

First .50 crossing per round per subgroup. Both orders share a pair score.
Directional scopes require a cue from only one endpoint. The other endpoint
is the candidate listener. A step is the last per source per half-second
bin at age 1..127, with listener interpolated inside the reported radius.
Gun means the last recorded discharge at age 32..127. Near gun uses a
1100-unit distance sensitivity check only, not a weapon sound radius.
No acoustic occlusion, masking, recipient or attention labels. Potential
sight uses the preceding four snapshots. Smoke is a ray intersection,
including rays blocked by walls. All inputs are spectator estimates.
"""

import numpy as np
import pandas as pd
from gaplanes16 import calls
from gapvoice16 import steps
from history16 import OUT, development, load_forecasts


def main():
    d = load_forecasts()[0]
    h = development()[1]
    lanes = np.load(OUT / "gaplanes-maps-local.npz")
    q = lanes["quiet_forward"]
    r, i, j = [lanes[k][q] for k in ("r", "i", "j")]
    assert len(r) == 2534 and r.max() < len(d)
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    total = np.unique(rd).size
    time = d.seconds.to_numpy()[r]
    series = pd.factorize(d.series.iloc[r])[0]
    n = series.max() + 1
    w = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
    archive = np.load(OUT / "demosound-local.npz")
    available = archive["available"][r]
    cue = steps(h, r, archive["events"][r, -4:, :, 1])
    view = np.load(OUT / "pastview-local.npz")
    seen = view["possible"]
    smoke = view["smoke"]
    age = np.load(OUT / "fireclock-local.npz")["age"]
    a = np.arange(len(r))

    def flags(source, listener):
        step = (cue[a, :, source, listener] > 0).any(1)
        lag = age[r, source].astype(int)
        assert ((lag < 0) | (lag >= 32)).all()
        t = -1 - lag.clip(min=0) // 32
        frac = (lag.clip(min=0) % 32)[:, None] / 32

        def pos(slot):
            return (1 - frac) * h[r, t, slot, :3] + frac * h[r, t - 1, slot, :3]

        gun = lag >= 32
        near = gun & (np.linalg.norm(pos(source) - pos(listener), axis=1) <= 1100)
        sight = seen[r, -5:-1, listener, source].any(1)
        return step, gun, near, sight

    st, gt, nt, vt = flags(i, j)
    sc, gc, nc, vc = flags(j, i)
    step = st | sc
    gun = gt | gc
    sight = vt | vc
    now = smoke[r, -1, i, j] | smoke[r, -1, j, i]
    past = smoke[r, -5:-1, i, j].any(1) | smoke[r, -5:-1, j, i].any(1)
    events = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    raw = np.c_[events[r, i, j, 0], events[r, j, i, 0]]
    times = np.where(raw > 0, raw, 321)
    tick = times.min(1)
    y = tick <= 192
    groups = dict(
        all=r >= 0,
        step=step,
        gun=gun,
        near_gun=nt | nc,
        step_only=step & ~gun,
        gun_only=gun & ~step,
        both=step & gun,
        neither=available & ~step & ~gun,
        sight=sight,
        smoke_now=now,
        smoke_past=past,
        step_no_sight=step & ~sight,
        gun_no_sight=gun & ~sight,
        no_markers=available & ~(step | gun | sight | now | past),
        step_one_way=(st ^ sc) & ~gun & ~sight,
        gun_one_way=(gt ^ gc) & ~step & ~sight & available,
    )
    rows = []
    for split in ("teams", "maps"):
        z = np.load(OUT / f"gaplanes-{split}-local.npz")
        for key in ("r", "i", "j", "quiet_forward"):
            np.testing.assert_array_equal(z[key], lanes[key])
        p = z["forward"][q]
        delta = (z["base"][q] - y) ** 2 - (p - y) ** 2
        reverse = (z["reverse"][q] - y) ** 2 - (p - y) ** 2
        for label, m in groups.items():
            if not m.any():
                continue
            count = w @ np.bincount(series[m], minlength=n)
            draws = w @ np.bincount(series[m], weights=delta[m], minlength=n)
            lo, hi = np.quantile(draws[count > 0] / count[count > 0], [0.025, 0.975])
            ix = calls(rd[r], time, p, m, 0.5)
            hit = ix[y[ix]]
            directional = label.endswith("one_way")
            source_t = st if label == "step_one_way" else gt
            listener = source_t[hit].astype(int)
            rows.append(
                dict(
                    split=split,
                    scope=label,
                    pairs=m.sum(),
                    events=y[m].sum(),
                    sound_available=available[m].sum(),
                    gain_base=delta[m].mean(),
                    low=lo,
                    high=hi,
                    gain_reverse=reverse[m].mean(),
                    rounds=total,
                    eligible=np.unique(rd[r[m]]).size,
                    calls=len(ix),
                    coverage=len(ix) / total,
                    hits=len(hit),
                    precision=len(hit) / len(ix) if len(ix) else np.nan,
                    lead_s=np.median(tick[hit]) / 64 if len(hit) else np.nan,
                    one_second=(tick[hit] >= 64).sum(),
                    listener_hits_first=(times[hit, listener] < times[hit, 1 - listener]).sum()
                    if directional
                    else np.nan,
                    listener_hurt_first=(times[hit, listener] > times[hit, 1 - listener]).sum()
                    if directional
                    else np.nan,
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapcue.csv", index=False)
    print(out.query("split=='maps' or scope in ['step_one_way','gun_one_way']").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
