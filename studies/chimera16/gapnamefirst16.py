"""First-sider commentary on fixed gaplanes quiet .50 development calls.

Subsets are applied after pair selection. Full HP proxies no earlier damage,
not no sight or fire. Margin is the gap between conditional T and CT scores.
Absolute score multiplies favored conditional share by pair forecast. Ties
are not correct directional calls. Brier control splits pair mass equally.
Lead is to the named pair's first firearm damage, not necessarily the round's.
"""

import numpy as np
import pandas as pd
from gaplanes16 import calls
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    full = (np.load(OUT / "finepose-local.npy", mmap_mode="r")[: len(d), -1, :, 5] == 100).all(1)
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    history = np.load(OUT / "allhit-local.npz")
    earliest = np.full(rd.max() + 1, np.inf)
    np.minimum.at(earliest, rd[history["r"]], history["tick"])
    before = d.seconds.to_numpy() * 64 < earliest[rd]
    rows = []
    for split in ("teams", "maps"):
        z = np.load(OUT / f"gaplanes-{split}-local.npz")
        q = np.load(OUT / f"gappairside-{split}-local.npz")
        for key in ("r", "i", "j"):
            np.testing.assert_array_equal(z[key], q[key])
        ix = calls(rd[z["r"]], d.seconds.to_numpy()[z["r"]], z["forward"], z["quiet_forward"], 0.5)
        r, i, j = [z[k][ix] for k in ("r", "i", "j")]
        p = z["forward"][ix]
        cond = q["forward"][ix]
        margin = abs(2 * cond - 1)
        score = p * np.maximum(cond, 1 - cond)
        tick = gun[r, :, :, 0]
        t = np.where((tick > 0) & (tick <= 192), tick, 193)
        first = t.min((1, 2))
        a = t[np.arange(len(ix)), i, j]
        b = t[np.arange(len(ix)), j, i]
        lag = np.minimum(a, b)
        hit = lag < 193
        tie = hit & (a == b)
        right = (a != b) & ((a < b) == (cond >= 0.5))
        wrong = (a != b) & ~right
        assert (hit == (right | wrong | tie)).all()
        g = pd.factorize(d.series.iloc[r])[0]
        n = g.max() + 1
        w = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
        for scope, mask in dict(
            quiet=p >= 0.5, full_hp=full[r], before_untied_damage=before[r], prior_loss=~full[r]
        ).items():
            for level, m in dict(
                all=mask,
                high_pair=p >= 0.7,
                mid_pair=p < 0.7,
                low_margin=margin < 0.2,
                medium_margin=(margin >= 0.2) & (margin < 0.4),
                high_margin=margin >= 0.4,
                high_both=(p >= 0.7) & (margin >= 0.4),
                absolute50=score >= 0.5,
            ).items():
                u = m & mask
                if not u.any():
                    continue
                mass = w @ np.bincount(g[u], minlength=n)
                frac = w @ np.bincount(g[u], weights=right[u], minlength=n)
                diff = (0.5 * p - right) ** 2 - (score - right) ** 2
                gain = w @ np.bincount(g[u], weights=diff[u], minlength=n)
                lo, hi = np.quantile(frac[mass > 0] / mass[mass > 0], [0.025, 0.975])
                gl, gh = np.quantile(gain[mass > 0] / mass[mass > 0], [0.025, 0.975])
                if np.unique(g[u]).size < 3:
                    lo = hi = gl = gh = np.nan
                good = right & u
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        group=level,
                        calls=u.sum(),
                        series=np.unique(g[u]).size,
                        coverage=u.sum() / np.unique(rd).size,
                        pair_score=p[u].mean(),
                        pair_hits=hit[u].sum(),
                        pair_rate=hit[u].mean(),
                        correct=good.sum(),
                        wrong=wrong[u].sum(),
                        ties=tie[u].sum(),
                        no_hit=(~hit[u]).sum(),
                        predicted=score[u].mean(),
                        absolute=right[u].mean(),
                        low=lo,
                        high=hi,
                        conditional=good.sum() / (u & (a != b)).sum() if (u & (a != b)).any() else np.nan,
                        lead_s=np.median(lag[good]) / 64 if good.any() else np.nan,
                        one_second=(good & (lag >= 64)).sum(),
                        also_first_global=(good & (lag == first)).sum(),
                        gain_vs_half_pair=diff[u].mean(),
                        gain_low=gl,
                        gain_high=gh,
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapnamefirst.csv", index=False)
    print(
        out.query("scope!='prior_loss' and group in ['all','high_pair','high_margin','absolute50']")
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
