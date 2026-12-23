"""Evaluate buffered damage forecasting and balanced-budget spectator review."""

import numpy as np
import pandas as pd
from crocoiteeuclaseindigocal16 import order
from crocoiteeuclasequartznet16 import FILE, MODES, OUT, SPLITS
from crocoiteeuclasetopazcue16 import FILE as CUE
from crocoiteeuclasezirconlead16 import FILE as BASE
from crocoiteeuclasezirconlead16 import target
from crocoiteeuclasezirconscore16 import ANGLE, NET, load, score
from crocoitefeedscore16 import first


def main():
    b, z, d, plan = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    ticks = z["t"][b["s"]]
    with np.load(ANGLE) as a:
        b["eligible"] = a["eligible"]
    early, late = target(b)
    print("target", early.sum(), late.sum(), len(ids), len(np.unique(r[late.any((1, 2))])))
    y = late.reshape(-1, 50)
    n = np.arange(len(r))
    i, gun, t, valid, _ = order(b)
    _, g = np.unique(d.series.to_numpy()[ids][r], return_inverse=True)
    m = g.max() + 1
    counts = np.random.default_rng(359).multinomial(m, np.ones(m) / m, size=3000)

    def draw(ix):
        return counts @ np.bincount(g[ix], minlength=m)

    with np.load(CUE) as c:
        fresh = c["joint"][..., 2].reshape(len(r), 50) == 0
        joint = c["joint"][..., 5].reshape(len(r), 50) > 0
        wrong = c["wrong"][..., 5].reshape(len(r), 50) > 0
    rows = []
    review = []
    with np.load(FILE) as f, np.load(NET) as a, np.load(BASE) as prior:
        for split in SPLITS:
            key = split + "_"
            p = {
                k: f[key + k + "_aux"][..., 1].astype(float).reshape(y.shape)
                for k in MODES
                if k not in ("direct", "nonfatal")
            }
            p["specialist"] = prior[key + "factor"].reshape(y.shape)
            val = {}
            for k, q in p.items():
                assert not q[~b["eligible"].reshape(y.shape)].any()
                val[k] = np.c_[((q - y) ** 2).sum(1), -np.log(np.where(y, q, 1 - q).clip(1e-12)).sum(1)]
            score(rows, d, {"all": plan["all"]}, split, "delay", val, ["brier", "log"], "factor")
            # Different event definitions. Only compare rankings at equal replay budgets.
            p["danger"] = a[key + "strong_aux"].reshape(-1, 50, 4)[:, :, :3].sum(2)
            p["angle"] = a[key + "strong_aux"].reshape(-1, 50, 4)[:, :, 1]
            for name, v in dict(all=True, fresh=fresh, joint=joint, wrong=wrong).items():
                for method in ("100", "200", "first10", "first20", "first30"):
                    ranks = {}
                    for mode, q in p.items():
                        risk = q * v
                        pred = risk.max(1)
                        pick = risk.argmax(1)
                        if method.startswith("first"):
                            if mode in ("danger", "angle"):
                                continue
                            cut = int(method[5:]) / 100
                            ix = first(r, ticks, pred >= cut, pred)
                        else:
                            best = first(r, -pred, pred > 0, pred)
                            ix = best[np.argsort(-pred[best], kind="stable")[: int(method)]]
                            assert len(ix) == int(method)
                        if not len(ix):
                            continue
                        assert len(ix) == len(np.unique(r[ix]))
                        victim = pick // 5
                        shooter = 5 * (1 - victim // 5) + pick % 5
                        yes = y[n, pick]
                        lag = b["give"][n, victim, pick % 5]
                        direct = b["y"][n, victim, pick % 5]
                        initial = direct & (i[:, 0] == victim) & (t[:, 0] < t[:, 1])
                        trade = initial & valid & (i[:, 1] == shooter)
                        streak = initial & valid & (gun[:, 1] == shooter)
                        h = ix[yes[ix]]
                        miss = ix[~yes[ix]]
                        falls = h[direct[h]]
                        den = draw(ix)
                        samples = np.divide(draw(h), den, out=np.full(len(den), np.nan), where=den > 0)
                        low, high = np.nanquantile(samples, [0.025, 0.975])
                        ranks[mode] = dict(
                            n=len(ix),
                            coverage=len(ix) / len(ids),
                            mean=pred[ix].mean() if mode in MODES else np.nan,
                            hits=len(h),
                            false=len(miss),
                            precision=len(h) / len(ix),
                            low=low,
                            high=high,
                            early=early[n, victim, pick % 5][ix].sum(),
                            killed=len(falls),
                            first=initial[h].sum(),
                            trade=trade[h].sum(),
                            streak=streak[h].sum(),
                            lead=np.median(lag[h]) / 64 if len(h) else np.nan,
                            death=np.median(b["lag"][falls, victim[falls]]) / 64 if len(falls) else np.nan,
                            samples=samples,
                        )
                        if mode == "factor" and split == "strict" and name == "fresh" and method == "first20":
                            for j in np.r_[h[trade[h]][:1], h[streak[h]][:1], h[~direct[h]][:1], miss[:2]]:
                                print(
                                    j,
                                    pick[j],
                                    pred[j],
                                    yes[j],
                                    lag[j],
                                    b["take"][j, victim[j], pick[j] % 5],
                                    direct[j],
                                    trade[j],
                                    streak[j],
                                    t[j, :2],
                                )
                    ref = ranks.get("factor", {}).get("samples")
                    for mode, metrics in ranks.items():
                        samples = metrics.pop("samples")
                        lo, hi = np.nanquantile(samples - ref, [0.025, 0.975]) if ref is not None else (np.nan, np.nan)
                        review.append(
                            dict(
                                split=split,
                                mask=name,
                                method=method,
                                mode=mode,
                                **metrics,
                                minus_factor_low=lo,
                                minus_factor_high=hi,
                            )
                        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasequartzbuffercompare.csv", index=False, float_format="%.10f")
    pd.DataFrame(review).to_csv(OUT / "crocoiteeuclasequartzreview.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
