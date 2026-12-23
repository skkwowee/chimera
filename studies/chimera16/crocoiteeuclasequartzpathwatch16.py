"""Spectator ranking and first crossing, measured from the original landmark."""

import numpy as np
import pandas as pd
from crocoiteeuclasequartzpathscore16 import FILE, LABEL, MODES, OUT, SPLITS, load, truth
from crocoitefeedscore16 import first


def evaluate(file, modes, ref, suffix):
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    ticks = z["t"][b["s"]]
    y = truth()
    _, g = np.unique(d.series.to_numpy()[ids][r], return_inverse=True)
    m = g.max() + 1
    counts = np.random.default_rng(553).multinomial(m, np.ones(m) / m, size=3000)

    def draw(ix):
        return counts @ np.bincount(g[ix], minlength=m)

    with np.load(LABEL) as f:
        labels = {k: f[k].reshape(len(r), 50) for k in f.files}
    rows = []
    n = np.arange(len(r))
    with np.load(file) as f:
        for split in SPLITS:
            bank = {mode: f[split + "_" + mode].reshape(y.shape) for mode in modes}
            for target, col, cut in [("help", 3, 0.08), ("reply", 2, 0.15), ("window", 1, 0.25), ("traded", 6, 0.03)]:
                for method in ("top100", "first"):
                    ranks = {}
                    for mode, p in bank.items():
                        q = p[:, :, col]
                        pick = q.argmax(1)
                        risk = q.max(1)
                        if method == "top100":
                            best = first(r, -risk, risk > 0, risk)
                            ix = best[np.argsort(-risk[best], kind="stable")[:100]]
                            assert len(ix) == 100
                        else:
                            ix = first(r, ticks, risk >= cut, risk)
                        if not len(ix):
                            continue
                        assert len(ix) == len(np.unique(r[ix]))
                        yes = y[n, pick, col]
                        h = ix[yes[ix]]
                        miss = ix[~yes[ix]]

                        def field(k, pick=pick):
                            return labels[k][n, pick]

                        lag = b["give"][n, pick // 5, pick % 5]
                        den = draw(ix)
                        samples = np.divide(draw(h), den, out=np.full(len(den), np.nan), where=den > 0)
                        low, high = np.nanquantile(samples, [0.025, 0.975])

                        def median(t, h=h):
                            return np.median(t[h]) / 64 if len(h) else np.nan

                        delay = {"help": "allylag", "reply": "ownlag", "traded": "lost"}.get(target)
                        ranks[mode] = dict(
                            n=len(ix),
                            coverage=len(ix) / len(ids),
                            mean=risk[ix].mean(),
                            hits=len(h),
                            false=len(miss),
                            precision=len(h) / len(ix),
                            low=low,
                            high=high,
                            early=field("early")[ix].sum(),
                            late=field("late")[ix].sum(),
                            lead=median(lag),
                            response=median(lag + field(delay)) if delay else np.nan,
                            samples=samples,
                            **{
                                k: field(k)[h].sum()
                                for k in ("clean", "before", "after", "tie", "immediate", "reply", "direct", "traded")
                            },
                        )
                        if mode == ref and target == "help" and split == "strict" and method == "first":
                            for j in np.r_[
                                h[field("before")[h]][:1],
                                h[field("traded")[h]][:1],
                                h[field("after")[h]][:1],
                                miss[field("late")[miss]][:1],
                                miss[:1],
                            ]:
                                print(
                                    j,
                                    pick[j],
                                    risk[j],
                                    yes[j],
                                    lag[j],
                                    *[
                                        field(k)[j]
                                        for k in ("allylag", "death", "lost", "direct", "traded", "prior", "firstmate")
                                    ],
                                )
                    base = ranks.get(ref, {}).get("samples")
                    for mode, metrics in ranks.items():
                        samples = metrics.pop("samples")
                        lo, hi = (
                            np.nanquantile(samples - base, [0.025, 0.975]) if base is not None else (np.nan, np.nan)
                        )
                        rows.append(
                            dict(
                                split=split,
                                method=method,
                                target=target,
                                threshold=cut if method == "first" else np.nan,
                                mode=mode,
                                **metrics,
                                minus_ref_low=lo,
                                minus_ref_high=hi,
                            )
                        )
    pd.DataFrame(rows).to_csv(OUT / ("crocoiteeuclasequartz" + suffix + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    evaluate(FILE, MODES, "factor", "pathwatch")
