"""Development OOF winner calibration by live economy and firing context.
Positive residual means underprediction of T (or the advantaged side in
folded rows). Premium = AK/M4/AWP only. Keep full series-round weights.
Repeated windows and overlapping subgroups; exploratory, no model fit.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from swing15 import weights


def main():
    d = load_forecasts()[0]
    n = len(d)
    x = development()[1][:n, -1]
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:n, -1]
    held, clip, reload = np.load(OUT / "readystate-local.npy", mmap_mode="r")[:n, -1].transpose(2, 0, 1)
    live = x[:, :, 5] > 0
    plant = x[:, 0, 13] > 0
    shot = np.load(OUT / "fireclock-local.npz")["counts"][:n]
    fire = shot.any((1, 2))
    recent = shot[:, -1].any(1)

    def delta(a):
        return (a[:, :5] * live[:, :5]).sum(1).astype(float) - (a[:, 5:] * live[:, 5:]).sum(1)

    count = delta(live)
    parity = count == 0
    gear = delta(x[:, :, 7])
    premium = delta(inv[:, :, 6:10].any(2))
    ready = delta((held >= 4) & (clip > 0) & (reload == 0))
    awp = delta(inv[:, :, 6])
    utility = delta(inv[:, :, 1:6].sum(2))
    masks = dict(
        all=np.ones(n, bool),
        equal=parity,
        t_more=count > 0,
        ct_more=count < 0,
        balanced=parity & (abs(gear) < 2500),
        equal_premium=parity & (premium == 0),
        both_poor=parity & ((x[:, :, 7] * live).sum(1) < 1500 * live.sum(1)),
    )
    folded = {}
    for name, a, cut in [
        ("gear", gear, 2500),
        ("large_gear", gear, 7500),
        ("premium", premium, 1),
        ("multi_premium", premium, 2),
        ("ready", ready, 1),
        ("awp", awp, 1),
        ("utility", utility, 3),
        ("premium_even_gear", premium, 1),
    ]:
        base = parity & (abs(a) >= cut)
        if name == "premium_even_gear":
            base &= abs(gear) < 2500
        masks["t_" + name] = base & (a > 0)
        masks["ct_" + name] = base & (a < 0)
        masks["adv_" + name] = base
        folded["adv_" + name] = a > 0
    sniper_ready = delta((inv[:, :, 6] > 0) & (held == 4) & (clip > 0) & (reload == 0))
    for key, flag in dict(
        gear_even=abs(gear) < 2500,
        hp_even=abs(delta(x[:, :, 5])) < 50,
        premium_even=premium == 0,
        held=sniper_ready * awp > 0,
        stowed=sniper_ready == 0,
        full=live.all(1),
    ).items():
        masks["adv_awp_" + key] = parity & (awp != 0) & flag
        folded["adv_awp_" + key] = awp > 0
    w = weights(d)
    y = d.win.to_numpy()
    rnd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    series = d.groupby("series").ngroup().to_numpy()
    rows = []
    for split in ("teams", "maps"):
        p = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        for name, flag in masks.items():
            win, pred = (
                (np.where(folded[name], y, 1 - y), np.where(folded[name], p, 1 - p)) if name in folded else (y, p)
            )
            for phase, m in dict(
                all=live.any(1),
                pre=~plant,
                post=plant,
                early=~plant & (d.seconds.to_numpy() <= 30),
                late=~plant & (d.seconds.to_numpy() > 60),
            ).items():
                for cue, k in dict(all=live.any(1), fire=fire, quiet=~fire, recent=recent).items():
                    ix = np.flatnonzero(flag & m & k)
                    if len(ix) < 25:
                        continue
                    v = w[ix] / w[ix].sum()
                    gap = win[ix] - pred[ix]
                    err = v @ gap
                    by = np.bincount(series[ix], weights=v * gap)
                    mass = np.bincount(series[ix], weights=v)
                    omit = (err - by) / (1 - mass).clip(min=1e-10)
                    rows.append(
                        dict(
                            split=split,
                            group=name,
                            phase=phase,
                            cue=cue,
                            n=len(ix),
                            rounds=np.unique(rnd[ix]).size,
                            series=(mass > 0).sum(),
                            same_sign=(by * err > 0).sum(),
                            observed=v @ win[ix],
                            forecast=v @ pred[ix],
                            bias=err,
                            omit_min=omit.min(),
                            omit_max=omit.max(),
                            first_bias=gap[np.unique(rnd[ix], return_index=True)[1]].mean(),
                            mass=w[ix].sum(),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "econerror.csv", index=False)
    a = out[(out.split == "teams") & (out.rounds >= 100) & (out.series == 16)].copy()
    print(a.nlargest(17, ["same_sign", "mass"]).round(4).to_string(index=False))
    print(a[(a.phase == "all") & (a.cue == "all")].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
