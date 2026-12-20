"""First spectator warning per eligible round with a named player.
Rank by delayed-hit probability, or any-hit probability for long_any.
First incoming enemy firearm damage in ticks 1..31 is too early for a
delayed warning even if a second shot hits after tick 31. Short rounds
remain in evaluation. Calibration uses the ranking model's stated target.
"""

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from history16 import OUT, load_forecasts


def alerts(split, data, dev, gun, stop):
    r, j = data["r"], data["j"]
    assert r.ndim == 1 and r.shape == j.shape and r.min() >= 0 and r.max() < len(dev)
    assert j.min() >= 0 and j.max() < 10 and len(np.unique(r * 10 + j)) == len(r)
    frame = dev.iloc[r]
    rd = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    sec = frame.seconds.to_numpy()
    incoming = gun[r, :, j, 0]
    assert incoming.shape == (len(j), 10) and (incoming <= stop[r, None]).all()
    tick = np.where(incoming > 0, incoming, 999).min(1)
    early = tick < 32
    delayed = (tick >= 32) & (tick <= 128)
    rows = []
    for model in ("move", "short", "long", "reverse", "long_any"):
        prob = data[model.removesuffix("_any")].astype(float)
        assert prob.shape == (len(r), 3) and np.isfinite(prob).all()
        np.testing.assert_allclose(prob.sum(1), 1, atol=1e-6)
        assert prob.min() >= -1e-7 and prob.max() <= 1 + 1e-7
        any_hit = model == "long_any"
        score = prob[:, 1:].sum(1) if any_hit else prob[:, 2]
        order = np.lexsort((j, -score, sec, rd))
        for threshold in (0.1, 0.2, 0.3):
            candidates = order[score[order] >= threshold]
            a = candidates[np.unique(rd[candidates], return_index=True)[1]]
            target = (delayed | early)[a] if any_hit else delayed[a]
            p = score[a]
            y = delayed[a]
            t = tick[a]
            count = len(a)
            bins = np.clip((10 * p).astype(int), 0, 9)
            ece = np.abs(np.bincount(bins, weights=p - target, minlength=10)).sum()
            rows.append(
                dict(
                    split=split,
                    model=model,
                    threshold=threshold,
                    eligible_rounds=len(np.unique(rd)),
                    calls=count,
                    t_calls=(j[a] < 5).sum(),
                    series=frame.iloc[a].series.nunique(),
                    short_round=(stop[r[a]] < 128).sum(),
                    too_early=early[a].sum(),
                    delayed=y.sum(),
                    no_hit=(t > 128).sum(),
                    lead1=((t >= 64) & (t <= 128)).sum(),
                    median_delayed_s=np.median(t[y]) / 64 if y.any() else np.nan,
                    median_hit_s=np.median(t[t <= 128]) / 64 if (t <= 128).any() else np.nan,
                    delayed_rate=y.mean() if count else np.nan,
                    delayed_mean=prob[a, 2].mean() if count else np.nan,
                    target_rate=target.mean() if count else np.nan,
                    mean=p.mean() if count else np.nan,
                    bias=(p - target).mean() if count else np.nan,
                    ece10=ece / count if count else np.nan,
                    brier=((p - target) ** 2).mean() if count else np.nan,
                )
            )
    return rows


def main(repaired=False):
    tag = "prior" if repaired else ""
    dev = load_forecasts()[0]
    stop = round_limits(dev)
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    rows = []
    for split in ("teams", "maps"):
        with np.load(OUT / f"delayrisk{tag}-{split}-local.npz") as cache:
            rows.extend(alerts(split, cache, dev, gun, stop))
    out = pd.DataFrame(rows)
    assert (out.calls == out.too_early + out.delayed + out.no_hit).all()
    out.to_csv(OUT / f"delayalert{tag}.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
