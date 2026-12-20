"""Predict first firearm damage in 3s with a full second before any firearm shot.
The negative class includes early gunfire and no damage. All quiet rows stay.
Extrapolate 0.5s motion by 1.6 and 2.0 for nominal 1 and 1.5 seconds.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from gaprace16 import design, fit
from history16 import OUT, development, folds, load_forecasts
from projectray16 import project


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r = design(h)[0]
    ext = project(d.iloc[r], h[r], scales=(1.6, 2.0))
    np.save(OUT / "gaplong-local.npy", ext)
    ix, x, tick = design(h, extended=ext)
    assert np.array_equal(r, ix)
    shot = np.load(OUT / "nextfire-local.npy")[r]
    first = np.where(shot > 0, shot, 193).min(1)
    late = first >= 64
    valid = r < n
    assert valid.sum() == 8854
    f = d.iloc[r[valid]].reset_index(drop=True)
    rd = f.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    rows = []
    for split in ("teams", "maps"):
        for task in ("either", "direction"):
            target = tick.min(1) <= 192 if task == "either" else (tick < tick[:, ::-1]).ravel()
            rep = 1 if task == "either" else 2
            quiet = late.repeat(rep)
            y = quiet & target
            use = valid.repeat(rep)
            models = {}
            for name in ["state", "forward", "long", "back"]:
                a = x[name]
                if rep == 1:
                    # One T-oriented row already includes both teams.
                    a = a[::2, 1:]
                models[name] = a
            pred = {name: np.full(len(y), np.nan) for name in [*models, "gate", "short_gate"]}
            for _, _, tr, te in folds(d, split == "maps"):
                assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
                a, b = np.isin(r, tr).repeat(rep), np.isin(r, te).repeat(rep)
                if not b.any():
                    continue
                for key, v in models.items():
                    pred[key][b] = fit(v, y, a, b)
                    if key in ("forward", "long"):
                        key2 = "gate" if key == "long" else "short_gate"
                        pred[key2][b] = fit(v, quiet, a, b) * fit(v, target, a & quiet, b)
            assert all(np.array_equal(np.isfinite(v), use) for v in pred.values())
            p = {k: v[use].reshape(-1, rep) for k, v in pred.items()}
            truth = y[use].reshape(-1, rep)
            np.savez(OUT / f"gaplong-{split}-{task}-local.npz", r=r[valid], **p)
            for key, scores in p.items():
                ctrl = "short_gate" if key == "gate" else "forward"
                delta = ((p[ctrl] - truth) ** 2 - (scores - truth) ** 2).mean(1)
                by = pd.Series(delta).groupby(f.series.to_numpy()).agg(["sum", "size"])
                sums = by.to_numpy()[np.random.default_rng(16).integers(len(by), size=(5000, len(by)))].sum(1)
                low, high = np.quantile(sums[:, 0] / sums[:, 1], [0.025, 0.975])
                peak = scores.max(1)
                for level in [0.2, 0.3] if rep == 1 else [0.1, 0.15]:
                    calls = choose(rd, f.seconds.to_numpy(), peak >= level)
                    pick = scores[calls].argmax(1)
                    good = truth[calls, pick]
                    hits = calls[good]
                    rows.append(
                        dict(
                            split=split,
                            task=task,
                            model=key,
                            control=ctrl,
                            level=level,
                            positive=truth.sum(),
                            brier=np.mean((scores - truth) ** 2),
                            gain=delta.mean(),
                            lower=low,
                            upper=high,
                            calls=len(calls),
                            coverage=len(calls) / len(np.unique(rd)),
                            hits=len(hits),
                            false_calls=(~good).sum(),
                            early=(~late[valid][calls]).sum(),
                            forecast=peak[calls].mean() if len(calls) else np.nan,
                            rate=good.mean() if len(calls) else np.nan,
                            lead=np.median(first[valid][hits]) / 64 if len(hits) else np.nan,
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gaplong.csv", index=False)
    print(
        out.query("split=='maps' and ((task=='either' and level==.2) or (task=='direction' and level==.1))")
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
