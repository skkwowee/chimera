"""AWP imbalance at equal live counts and firing sequences on scored development windows.

Holder means currently alive and carrying an AWP. Firearm events need not
come from that weapon or be audible. Other slots include earlier shooters
who died before cutoff. Consecutive half-second bins suggest order only.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from scipy.special import expit, logit
from social16 import peer_index
from swing15 import weights


def sequences(shots, own, holder):
    def by(mask):
        return (shots & mask[:, None, :]).any(2)

    h, t, e = by(holder), by(own & ~holder), by(~own)

    def then(a, b):
        return (a[:, :-1] & b[:, 1:]).any(1)

    hh, tt, ee = h.any(1), t.any(1), e.any(1)
    return dict(
        holder=hh,
        teammate=tt,
        opponent=ee,
        holder_only=hh & ~tt & ~ee,
        teammate_only=tt & ~hh & ~ee,
        opponent_only=ee & ~hh & ~tt,
        teammate_and_opponent=tt & ee & ~hh,
        holder_recent=h[:, 2:].any(1),
        holder_older_only=hh & ~h[:, 2:].any(1),
        holder_then_teammate=then(h, t),
        teammate_then_holder=then(t, h),
        opponent_then_holder=then(e, h),
        holder_then_opponent=then(h, e),
        opponent_then_teammate=then(e, t),
        teammate_then_opponent=then(t, e),
        opponent_without_holder=ee & ~hh,
        opponent_with_holder=ee & hh,
    )


def main():
    d = load_forecasts()[0]
    n = len(d)
    live = development()[1][:n, -1, :, 5] > 0
    awp = (np.load(OUT / "inventory-local.npy", mmap_mode="r")[:n, -1, :, 6] > 0) & live
    shots = np.load(OUT / "fireclock-local.npz")["counts"][:n] > 0

    def diff(x):
        return x[:, :5].sum(1) - x[:, 5:].sum(1)

    adv = diff(awp)
    base = (adv != 0) & (diff(live) == 0)
    own = (np.arange(10)[None, :] < 5) == (adv[:, None] > 0)
    holder = own & awp
    fake = np.take_along_axis(holder, peer_index(live), 1)
    assert np.array_equal(holder.sum(1), fake.sum(1))
    masks = {"any_fire": shots.any((1, 2)), "quiet": ~shots.any((1, 2))}
    ours = (shots & own[:, None, :]).any((1, 2))
    theirs = (shots & ~own[:, None, :]).any((1, 2))
    masks.update(one_side=ours ^ theirs, both_sides=ours & theirs)
    for i, label in enumerate(("older", "recent")):
        fired = shots[:, i * 2 : (i + 1) * 2].any(1)
        masks[label + "_one_side"] = (fired & own).any(1) ^ (fired & ~own).any(1)
    groups = dict(context=masks, actual=sequences(shots, own, holder), rotated=sequences(shots, own, fake))
    exact = np.load(OUT / "awpclock-local.npz")["counts"][:n] > 0
    assert not (exact & ~shots).any()
    masks["awp_discharge"] = (exact & own[:, None, :]).any((1, 2))
    masks["carrier_other_only"] = (shots & holder[:, None, :]).any((1, 2)) & ~masks["awp_discharge"]
    masks["fire_without_own_awp"] = masks["any_fire"] & ~masks["awp_discharge"]
    w = weights(d)
    series = d.groupby("series").ngroup().to_numpy()
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()

    def orient(v):
        return np.where(adv > 0, v, 1 - v)

    y = orient(d.win.to_numpy())
    rows = []
    for split in ("teams", "maps"):
        preds = np.load(OUT / f"conversion-{split}-local.npz")
        p = orient(preds["ref"])
        q = orient(preds["current_awp"])
        adjust = expit(logit(q.clip(1e-7, 1 - 1e-7)) - 0.15)
        for assignment, slices in groups.items():
            for group, flag in slices.items():
                ix = np.flatnonzero(base & flag)
                if len(ix) < 10:
                    continue
                v = w[ix] / w[ix].sum()
                residual = y[ix] - q[ix]
                by = np.bincount(series[ix], weights=v * residual)
                gain = w[ix] @ ((y[ix] - q[ix]) ** 2 - (y[ix] - adjust[ix]) ** 2)
                rows.append(
                    dict(
                        split=split,
                        assignment=assignment,
                        group=group,
                        windows=len(ix),
                        rounds=np.unique(rounds[ix]).size,
                        series=np.unique(series[ix]).size,
                        overpredicted_series=(by < 0).sum(),
                        observed=v @ y[ix],
                        forecast=v @ p[ix],
                        corrected=v @ q[ix],
                        residual=v @ residual,
                        extra_discount_brier_gain=gain,
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "shotrole.csv", index=False)
    print(out[out.split == "teams"].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
