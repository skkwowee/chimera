"""Historical speed changes among strict same-shooter development outcomes.

Horizontal displacement per half second converted to units/s. A slow
finish is under 75. Braking is a drop >=75 and acceleration a rise >=75.
These are movement proxies, not measured keypresses. Compare each actual
shooter with other living slots at the same cutoff, equally weighting
available alternatives per case. Side matching uses outcome identity.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    pose = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    fire = np.load(OUT / "nextfire-local.npy")
    rows = []
    for split in ("teams", "maps"):
        z = np.load(OUT / f"gapname-{split}-local.npz")
        r = z["r"][z["target"]]
        assert r.max() < len(d)
        shot = np.where(fire[r] > 0, fire[r], 193)
        assert ((shot == shot.min(1)[:, None]).sum(1) == 1).all() and shot.min() >= 32
        who = shot.argmin(1)
        idx = np.arange(len(r))
        x = pose[r][:, [8, 12, 16]]
        live = x[:, -1, :, 5] > 0
        sp = np.linalg.norm(np.diff(x[:, :, :, :2], axis=1), axis=3) * 2
        valid = (x[:, :, :, 5] > 0).all(1) & np.isfinite(sp).all(1) & (sp.max(1) <= 350)
        prev, now = sp[:, 0], sp[:, 1]
        delta = now - prev
        selfslot = np.arange(10) == who[:, None]
        team = np.arange(10) // 5 == who[:, None] // 5
        assert live[idx, who].all()
        slow = now < 75
        g = pd.factorize(d.series.iloc[r])[0]
        n = g.max() + 1
        draws = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
        for mode, mask in dict(
            unmatched=live, now25=abs(now - now[idx, who, None]) <= 25, prior25=abs(prev - prev[idx, who, None]) <= 25
        ).items():
            for side, allowed in dict(all=live, team=team).items():
                pool = valid & ~selfslot & mask & allowed
                for subset, eligible in dict(all=valid, slow=slow & valid).items():
                    alt = pool & eligible
                    take = eligible[idx, who] & alt.any(1)
                    if not take.any():
                        continue
                    weights = alt[take] / alt[take].sum(1, keepdims=True)
                    count = draws @ np.bincount(g[take], minlength=n)
                    for metric, val in dict(
                        brake=delta <= -75,
                        brake_slow=slow & (delta <= -75),
                        already_slow=slow & (prev < 75),
                        accelerate=delta >= 75,
                        speed=now,
                        previous=prev,
                        change=delta,
                    ).items():
                        observed = val[idx, who][take]
                        ctrl = (val[take] * weights).sum(1)
                        diff = observed - ctrl
                        total = draws @ np.bincount(g[take], weights=diff, minlength=n)
                        lo, hi = np.quantile(total[count > 0] / count[count > 0], [0.025, 0.975])
                        rows.append(
                            dict(
                                split=split,
                                match=mode,
                                side=side,
                                subset=subset,
                                metric=metric,
                                strict=len(r),
                                invalid_live=(live & ~valid).sum(),
                                invalid_actor=(~valid[idx, who]).sum(),
                                available=eligible[idx, who].sum(),
                                matched=take.sum(),
                                shooter=observed.mean(),
                                alternative=ctrl.mean(),
                                difference=diff.mean(),
                                low=lo,
                                high=hi,
                            )
                        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapbrake.csv", index=False)
    print(
        out.query(
            "side=='all' and match!='prior25'"
            " and ((subset=='all' and metric in ['brake','accelerate','change','speed'])"
            " or (subset=='slow' and metric in ['brake_slow','already_slow']))"
        )
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
