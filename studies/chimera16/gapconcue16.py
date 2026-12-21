"""Decompose gapconlift direction-only update on the full candidate.

Use only historical cues through cutoff, never outcome-selected triggers.
Any qualifying projected pair tags the snapshot. Activity windows cover
two seconds (gun ages 0..127, latest retained step in each half second
ages 1..127, HP difference, sampled potential sight/flash/smoke).
Smoke is a ray intersection even behind walls. In-radius opportunities
ignore masking and occlusion. No cue implies no recorded proxy here.

For identity controls restrict to a single opening with both teams able
to substitute a living player. Replace both endpoints by next live peers,
or retain step sources and change recipients only. Compare weighted local
gains on discordant windows, resampling the same series. The model update
never changes, so this tests enrichment, not causal input importance.
"""

import numpy as np
import pandas as pd
from gaplift16 import references
from gapvoice16 import steps
from history16 import OUT, development, load_forecasts
from order16 import weights
from scipy.special import expit, logit


def main():
    d = load_forecasts()[0]
    h = development()[1]
    y = d.win.to_numpy()
    w = weights(d)
    ids = pd.factorize(d.series, sort=True)[0]
    n = ids.max() + 1
    draw = np.random.default_rng(1515).integers(0, n, (20000, n))
    boot = np.array([(draw == k).sum(1) for k in range(n)]).T
    denom = boot @ np.bincount(ids, w)
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    z = np.load(OUT / "gapconsequence-maps-local.npz")
    r, i, j = [z[k] for k in ("r", "i", "j")]
    idx, rev, num = np.unique(r, return_inverse=True, return_counts=True)
    assert len(idx) == 2234 and idx.max() < len(d)
    live = h[r, -1, :, 5] > 0
    v = np.load(OUT / "pastview-local.npz")
    sight = v["possible"][idx, -5:].any(1)
    smoke = v["smoke"][idx, -5:].any(1)
    flash = (v["flash"][idx, -5:] > 0).any(1)
    gun = np.load(OUT / "fireclock-local.npz")["counts"][idx].any(1)
    dmg = h[idx, -5, :, 5] > h[idx, -1, :, 5]
    sound = np.load(OUT / "demosound-local.npz")
    assert sound["available"][idx].all()
    step = (steps(h, idx, sound["events"][idx, -4:, :, 1]) > 0).any(1)

    def swap(k):
        peer = k.copy()
        for delta in range(4, 0, -1):
            alt = k // 5 * 5 + (k + delta) % 5
            ok = live[np.arange(len(k)), alt]
            peer[ok] = alt[ok]
        return peer

    u, b = swap(i), swap(j)
    valid = (num == 1) & (np.bincount(rev, weights=(i != u) & (j != b)) > 0)

    def union(m):
        return np.bincount(rev, weights=m) > 0

    def cues(a, c):
        masks = {
            name: union(p[rev, a, c] | p[rev, c, a]) for name, p in dict(step=step, sight=sight, smoke=smoke).items()
        }
        masks.update(
            {name: union(p[rev, a] | p[rev, c]) for name, p in dict(gun=gun, hp_loss=dmg, flash=flash).items()}
        )
        masks["combat"] = masks["sight"] | masks["gun"] | masks["hp_loss"]
        masks["any"] = np.logical_or.reduce(list(masks.values()))
        masks["step_no_combat"] = masks["step"] & ~masks["combat"]
        return masks

    true = cues(i, j)
    wrong = cues(u, b)
    true["step_recipient"] = true["step"]
    wrong["step_recipient"] = union(step[rev, i, b] | step[rev, j, u])
    rows = []
    ref = pd.read_csv(OUT / "gapconlift.csv").query("scope=='all' and base=='candidate' and model=='direction_only'")
    for split in ("teams", "maps"):
        p = references(split, y, w)["candidate"][idx]
        cache = np.load(OUT / f"gapconmix-{split}-all-local.npz")
        np.testing.assert_array_equal(cache["r"], idx)
        shift = logit(cache["net_angles"]) - logit(cache["net_balanced"])
        pred = expit(logit(p) + shift)
        gain = (p - y[idx]) ** 2 - (pred - y[idx]) ** 2
        np.testing.assert_allclose(w[idx] @ gain, ref[ref.split == split].iloc[0].gain)

        def record(cue, scope, m, gain=gain, p=p, pred=pred, split=split):
            group = ids[idx[m]]
            weight = w[idx[m]]
            num = boot @ np.bincount(group, weight * gain[m], minlength=n)
            mass = boot @ np.bincount(group, weight, minlength=n)
            draws = np.divide(num, mass, out=np.full(len(num), np.nan), where=mass > 0)
            lo, hi = np.quantile(num / denom, [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    cue=cue,
                    scope=scope,
                    windows=m.sum(),
                    rounds=np.unique(rd[idx[m]]).size,
                    series=np.unique(group).size,
                    weight=weight.sum(),
                    mean_shift=np.average(abs(pred[m] - p[m]), weights=weight),
                    contribution=weight @ gain[m],
                    low=lo,
                    high=hi,
                    local=np.average(gain[m], weights=weight),
                )
            )
            return draws

        record("all", "all", idx >= 0)
        for key, m in true.items():
            if key != "step_recipient":
                current = record(key, "present", m)
                placebo = record(key, "absent", ~m)
                lo, hi = np.nanquantile(current - placebo, [0.025, 0.975])
                rows[-2].update(local_gap=rows[-2]["local"] - rows[-1]["local"], gap_low=lo, gap_high=hi)
            left = valid & m & ~wrong[key]
            right = valid & ~m & wrong[key]
            if left.any() and right.any():
                current = record(key, "actual_only", left)
                actual = rows[-1]["local"]
                placebo = record(key, "wrong_only", right)
                lo, hi = np.nanquantile(current - placebo, [0.025, 0.975])
                rows[-2].update(local_gap=actual - rows[-1]["local"], gap_low=lo, gap_high=hi)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapconcue.csv", index=False)
    print(out.query("split=='maps' or (scope=='actual_only' and split=='teams')").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
