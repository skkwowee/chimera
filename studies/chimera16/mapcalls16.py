"""First 1s incoming firearm warning per living slot and development round.
Quiet policy restricts eligibility before selecting the first crossing: no
own firearm discharge or HP loss in the previous second. Also report how
many unrestricted calls were quiet. Keep short rounds and late hits as misses.
Run --risk-only to smoke-test without writing a partial results file.
"""

import argparse

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from history16 import OUT, development, load_forecasts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--risk-only", action="store_true")
    args = parser.parse_args()
    dev = load_forecasts()[0]
    h = development()[1][: len(dev)]
    rd = dev.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    stop = round_limits(dev)
    r, j = np.where(h[:, -1, :, 5] > 0)
    sec = dev.seconds.to_numpy()[r]
    unit = rd[r] * 10 + j
    fire = np.load(OUT / "fireclock-local.npz")["counts"][r, -2:, j]
    quiet = (~fire.any(1)) & (h[r, -3, j, 5] == h[r, -1, j, 5])
    t = np.load(OUT / "delayreply-local.npy", mmap_mode="r")[r, j, 0]
    assert ((t >= 0) & (t <= stop[r])).all()
    y = (t > 0) & (t <= 64)
    order = np.lexsort((sec, unit))
    rows = []
    for split in ("teams", "maps"):
        models = {}
        for file, keys in [("maprisk", ("base", "reverse")), ("mappeek", ("recent", "motion"))]:
            if args.risk_only and file == "mappeek":
                continue
            with np.load(OUT / f"{file}-{split}-local.npz") as cache:
                np.testing.assert_array_equal([cache["r"], cache["j"]], [r, j])
                models.update({k: cache[k].reshape(-1) for k in keys})
        for policy, g in dict(all=r >= 0, quiet=quiet).items():
            eligible = len(np.unique(unit[g]))
            positives = len(np.unique(unit[g & y]))
            for model, p in models.items():
                assert p.shape == y.shape and ((p >= 0) & (p <= 1)).all()
                for threshold in (0.1, 0.2):
                    ix = order[g[order] & (p[order] >= threshold)]
                    a = ix[np.unique(unit[ix], return_index=True)[1]]
                    truth = y[a]
                    pred = p[a]
                    lead = t[a[truth]]
                    bins = np.minimum((10 * pred).astype(int), 9)
                    ece = np.abs(np.bincount(bins, weights=pred - truth, minlength=10)).sum()
                    count = len(a)
                    rows.append(
                        dict(
                            split=split,
                            policy=policy,
                            model=model,
                            threshold=threshold,
                            eligible_player_rounds=eligible,
                            positive_player_rounds=positives,
                            calls=count,
                            rounds=np.unique(rd[r[a]]).size,
                            coverage=count / eligible,
                            recall=len(lead) / positives,
                            quiet_calls=quiet[a].sum(),
                            quiet_hits=(quiet[a] & truth).sum(),
                            hits=len(lead),
                            false_alarms=(~truth).sum(),
                            late_65_128=(t[a] > 64).sum(),
                            short_round=(stop[r[a]] < 64).sum(),
                            lead16=(lead >= 16).sum(),
                            lead32=(lead >= 32).sum(),
                            median_lead_s=np.median(lead) / 64 if len(lead) else np.nan,
                            precision=truth.mean() if count else np.nan,
                            mean=pred.mean() if count else np.nan,
                            bias=(pred - truth).mean() if count else np.nan,
                            ece10=ece / count if count else np.nan,
                            brier=((pred - truth) ** 2).mean() if count else np.nan,
                        )
                    )
    out = pd.DataFrame(rows)
    assert (out.calls == out.hits + out.false_alarms).all()
    if not args.risk_only:
        out.to_csv(OUT / "mapcalls.csv", index=False)
    print(out.query("split=='maps'").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
