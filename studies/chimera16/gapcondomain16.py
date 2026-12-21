"""Frozen development replay audit of the gapconlift direction-only correction.
Keep original window weights within slices. Omission is retrospective, without
refitting. Anonymous series ranks are in sorted series order, not gain order.
Stage and map rows cover all snapshots, including unchanged ones, unless
explicitly restricted to updates. Incremental calibration ratio is the
origin-constrained residual slope on the probability change, descriptive
only. A ratio of one means the change has the right scale in aggregate.
Intervals resample whole series with fixed predictions and fixed subsets.
"""

import numpy as np
import pandas as pd
from gaplift16 import references
from history16 import OUT, development, load_forecasts
from order16 import weights
from scipy.special import expit, logit


def main():
    d = load_forecasts()[0]
    y = d.win.to_numpy()
    w = weights(d)
    series = pd.factorize(d.series, sort=True)[0]
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    maps = d["map"].to_numpy()
    sec = d.seconds.to_numpy()
    post = development()[1][: len(d), -1, 0, 13] > 0
    stage = np.select([post, sec < 40, sec < 80], ["postplant", "early", "middle"], default="late")
    original = pd.read_csv(OUT / "gapconlift.csv").query("base=='candidate' and model=='direction_only'")
    output = []
    draws = np.random.default_rng(1515).integers(0, 16, (20000, 16))
    boot = np.stack([(draws == i).sum(1) for i in range(16)], axis=1)
    for split in ("teams", "maps"):
        ref = references(split, y, w)["candidate"]
        for scope in ("all", "quiet"):
            with np.load(OUT / f"gapconmix-{split}-{scope}-local.npz") as f:
                r = f["r"]
                p = ref.copy()
                p[r] = expit(logit(ref[r]) + logit(f["net_angles"]) - logit(f["net_balanced"]))
            update = np.zeros(len(d), bool)
            update[r] = True
            diff = p - ref
            gain = (ref - y) ** 2 - (p - y) ** 2

            def logloss(q):
                z = np.clip(q, 1e-7, 1 - 1e-7)
                return -y * np.log(z) - (1 - y) * np.log1p(-z)

            loggain = logloss(ref) - logloss(p)

            def report(
                kind,
                key,
                mask,
                gain=gain,
                diff=diff,
                split=split,
                scope=scope,
                update=update,
                ref=ref,
                p=p,
                loggain=loggain,
            ):
                u = w * mask
                mass = u.sum()
                if not mass:
                    return
                by = np.bincount(series, u * gain)
                den = np.bincount(series, u)
                low = high = None
                if (den > 0).sum() >= 4:
                    b = boot @ den
                    low, high = np.quantile((boot @ by)[b > 0] / b[b > 0], [0.025, 0.975])
                var = u @ (diff**2)
                ratio_lo = ratio_hi = None
                if var and low is not None:
                    mass_var = boot @ np.bincount(series, u * diff**2)
                    use = mass_var > 0
                    ratio_lo, ratio_hi = np.quantile(0.5 + 0.5 * (boot @ by)[use] / mass_var[use], [0.025, 0.975])
                omit = ~mask
                output.append(
                    dict(
                        split=split,
                        scope=scope,
                        kind=kind,
                        key=key,
                        n=mask.sum(),
                        updates=(mask & update).sum(),
                        rounds=np.unique(rd[mask]).size,
                        series=(den > 0).sum(),
                        improved=(by > 0).sum(),
                        mass=mass,
                        win=u @ y / mass,
                        base=u @ ref / mass,
                        pred=u @ p / mass,
                        mean_abs_shift=u @ abs(diff) / mass,
                        ratio=(u @ ((y - ref) * diff)) / var if var else None,
                        ratio_lo=ratio_lo,
                        ratio_hi=ratio_hi,
                        brier=u @ ((y - p) ** 2) / mass,
                        gain=u @ gain / mass,
                        low=low,
                        high=high,
                        loggain=u @ loggain / mass,
                        contribution=u @ gain,
                        omit_gain=w[omit] @ gain[omit] / w[omit].sum() if omit.any() else None,
                    )
                )

            report("overall", "full", np.ones(len(d), bool))
            saved = original.query("split==@split and scope==@scope").iloc[0]
            np.testing.assert_allclose(
                [output[-1][k] for k in ["brier", "gain", "low", "high"]],
                saved[["brier", "gain", "lower", "upper"]].to_numpy(float),
                atol=1e-10,
            )
            report("overall", "updated", update)
            for kind, group in [("map", maps), ("series", series), ("stage", stage)]:
                for k in np.unique(group):
                    report(kind, k, group == k)
                    if kind == "stage":
                        report("updated_stage", k, update & (group == k))
            for kind, group, levels in [
                ("map", maps, [1, 2]),
                ("series", series, [1, 2, 3]),
                ("round", rd, [1, 5, 10, 20]),
            ]:
                ids, idx = np.unique(group, return_inverse=True)
                rank = np.argsort(np.bincount(idx, w * gain))
                for k in levels:
                    report("omit_best_" + kind, k, ~np.isin(group, ids[rank[-k:]]))
            for key, lo, hi in [("negative", -1, 0), ("positive", 0, 1), ("minus2", -1, -0.02), ("plus2", 0.02, 1)]:
                report("shift", key, update & (diff >= lo) & (diff < hi))
            for k in [0.01, 0.02, 0.05]:
                report("magnitude_ge", k, abs(diff) >= k)
    out = pd.DataFrame(output)
    out.to_csv(OUT / "gapcondomain.csv", index=False)
    print(out.query("scope=='all' and kind not in ('series','stage')").round(7).to_string(index=False))


if __name__ == "__main__":
    main()
