"""Fixed +32 opening-side win forecasts. Development diagnostics only.

One intact 5v4 per round. Freeze all models before analysis. Uncertainty
resamples whole series within each pool, without repeating training.
Teams and maps evaluate the same core outcomes and are never pooled.
Extra minus core intervals use independent draws, conditional on the
shared trained models. The simultaneous band covers only the explicit
18 contrasts, without correction for other analyses or searches. Treat
every subgroup and every omission as exploratory, never as a new gate.
Realized five-second swings and wins are for retrospective accounting only.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from scipy.stats import t as student

DRAWS = 20000


def data(d, n, split):
    with np.load(OUT / f"exactchain-{split}-local.npz") as z, np.load(OUT / "exactfield-local.npz") as t:
        ix = (t["age"] == 32) & ((t["r"] >= n) == (split == "extra"))
        j = z["age"] == 32
        for key in ("r", "age", "tick"):
            np.testing.assert_array_equal(t[key][ix], z[key][j])
        r, x, k, clock, dying, tag = [t[key][ix] for key in ("r", "now", "k", "clock", "dying", "tags")]
        assert len(np.unique(r)) == len(r)
        f = d.iloc[r][["series", "demo", "map"]].copy().reset_index(drop=True)
        f["demo"] = f.series.astype(str) + "/" + f.demo
        f["y"] = (d.win.to_numpy()[r] == (k < 5)).astype(int)
        f["side"] = np.where(k < 5, "T", "CT")
        f["round_clock"] = clock
        live = x[..., 5] > 0
        ours = k[:, None] // 5 == np.arange(10) // 5
        assert (live.sum(1) == 9).all() and ((ours & live).sum(1) == 5).all()
        sign = np.where(ours, 1, -1)
        for name, index in (("health", 5), ("gear", 7)):
            f[name] = (sign * live * x[..., index]).sum(1)
        f["killer_hp"] = x[np.arange(len(k)), k, 5]
        f["net"] = z["net"][j]
        np.testing.assert_array_equal(f.net, (-sign * (dying <= 320)).sum(1))
        f["first"] = np.select(
            [tag[:, 0] < 0, tag[:, 0] == k, tag[:, 0] // 5 == k // 5, tag[:, 1] == k],
            ["none", "same", "ally", "traded"],
            default="other",
        )
        f["p"] = z["win_economy"][j]
        f["q"] = z["win_base_5_full"][j]
        lead = np.arange(-1, 2)
        base, full = z["base"][j], z["base_5_full"][j]
        truth = np.sign(f.net.to_numpy())[:, None] == lead
        f["edge_gain"] = ((base - truth) ** 2 - (full - truth) ** 2).sum(1)
        f["edge"] = full @ lead
        f["old_edge"] = base @ lead
        f["reduce_pred"] = full[:, 0]
        f["reduce_base"] = base[:, 0]
        f["reduced"] = truth[:, 0]
        for name in ["base", "base_5_action", "base_5_peer_aim", "base_5_opening", "single5", "base_2_full"]:
            f[name] = z["win_" + name][j]
        f["recent"] = np.where((t["cues"][ix, 0, :, 0] > 0).any(1), "fired", "quiet")
    assert (f[["p", "q"]] > 0).all().all() and (f[["p", "q"]] < 1).all().all()
    f["shift"] = f.q - f.p
    f["gain"] = (f.y - f.p) ** 2 - (f.y - f.q) ** 2
    f["align"] = 2 * f["shift"] * (f.y - f.p)
    f["penalty"] = f["shift"] ** 2
    np.testing.assert_allclose(f.gain, f["align"] - f.penalty, atol=1e-12)
    # Frozen-clock and economic bins are in the opener's coordinates.
    f["margin"] = np.select([f.p < 0.5, f.p < 0.65, f.p < 0.8], ["behind", "50_65", "65_80"], default="80_plus")
    f["time"] = np.select([clock < 20, clock < 40, clock < 70], ["under20", "20_40", "40_70"], default="70_plus")
    f["hp"] = np.select([f.health <= 0, f.health <= 100], ["nonpositive", "1_100"], default="101_plus")
    f["buy"] = np.select([f.gear < 0, f.gear < 5000], ["deficit", "0_4999"], default="5000_plus")
    f["opener"] = np.select([f.killer_hp < 35, f.killer_hp < 100], ["under35", "35_99"], default="100")
    delta = f["shift"]
    f["direction"] = np.select(
        [delta <= -0.05, delta < 0, delta < 0.05], ["down_big", "down_small", "up_small"], default="up_big"
    )
    f["size"] = np.select(
        [abs(delta) < 0.01, abs(delta) < 0.03, abs(delta) < 0.05], ["under1", "1_3", "3_5"], default="5_plus"
    )
    f["result"] = np.where(f.y, "win", "loss")
    f["ct_move"] = f.side + "_" + f.direction
    f["ct_time"] = f.side + "_" + f.time
    f["map_side_time"] = f["map"] + "_" + f.ct_time
    f["swing"] = np.where(f.net == 0, "same", np.where(f.net > 0, "extend", "reduce"))
    return f


def resample(series, seed):
    codes = pd.factorize(series)[0]
    m = codes.max() + 1
    draws = np.random.default_rng(seed).multinomial(m, np.ones(m) / m, size=DRAWS)
    size = draws @ np.bincount(codes)

    def boot(x):
        return draws @ np.bincount(codes, weights=x) / size

    return boot


def interval(v):
    low, high = np.quantile(v, [0.025, 0.975])
    return dict(low=low, high=high)


def detail(a):
    p, q, y, shift, gain = a[["p", "q", "y", "shift", "gain"]].to_numpy().T
    residual = y - p
    good = gain > 0
    return dict(
        n=len(p),
        series=a.series.nunique(),
        rate=y.mean(),
        economy=p.mean(),
        chain=q.mean(),
        old_brier=np.mean((p - y) ** 2),
        new_brier=np.mean((q - y) ** 2),
        gain=gain.mean(),
        alignment=2 * np.mean(shift * residual),
        penalty=np.mean(shift**2),
        correction=np.mean(shift),
        shift_sd=np.std(shift),
        score_sd=np.std(gain),
        correct=good.sum(),
        credit=np.maximum(gain, 0).mean(),
        debit=np.minimum(gain, 0).mean(),
    )


def omit(f, split, key):
    g = f.groupby(key).gain.agg(["size", "sum", "mean"])
    numerator = f.gain.sum() - g["sum"]
    den = len(f) - g["size"]
    loo = numerator / den
    result = dict(
        split=split,
        scope="influence",
        group=key,
        n=len(g),
        gain=f.gain.mean(),
        positive=(g["sum"] > 0).sum(),
        equal=g["mean"].mean(),
        omit_min=loo.min(),
        omit_max=loo.max(),
    )
    for k in [2, 5]:
        if len(g) <= k:
            continue
        order = np.triu_indices(len(g), 1)
        if k == 2:
            a, b = order
            value = (f.gain.sum() - g["sum"].to_numpy()[a] - g["sum"].to_numpy()[b]) / (
                len(f) - g["size"].to_numpy()[a] - g["size"].to_numpy()[b]
            )
            result.update(omit_two_min=value.min(), omit_two_max=value.max())
        if key != "map":
            for name, h in [("best", g.nlargest(k, "sum")), ("worst", g.nsmallest(k, "sum"))]:
                result[f"drop_{name}{k}"] = (f.gain.sum() - h["sum"].sum()) / (len(f) - h["size"].sum())
    return result


def components(f):
    # The between-class term describes how well corrections separate the
    # net lead changes at five seconds. The remaining term measures win
    # alignment within the same realized numerical swing class.
    by = f.groupby("swing")
    residual = f.y - f.p
    m = by["shift"].transform("mean")
    r = by.y.transform("mean") - by.p.transform("mean")
    terms = dict(
        mean_bias=np.full(len(f), 2 * residual.mean() * f["shift"].mean()),
        between_net=2 * (m - m.mean()) * (r - r.mean()),
        within_net=2 * (f["shift"] - m) * (residual - r),
        minus_penalty=-f.penalty,
    )
    np.testing.assert_allclose(sum(np.mean(t) for t in terms.values()), f.gain.mean())
    return terms


def calibration(f, key):
    y = f.y.to_numpy()
    p = f[key].to_numpy()
    # Probability-scale slope, no recalibration applied.
    slope = np.mean((p - p.mean()) * (y - y.mean())) / np.var(p)
    bins = np.floor(p * 10).astype(int)
    reliability = resolution = ece = 0.0
    for b in np.unique(bins):
        ix = bins == b
        residual = y[ix].mean() - p[ix].mean()
        reliability += ix.mean() * residual**2
        resolution += ix.mean() * (y[ix].mean() - y.mean()) ** 2
        ece += ix.mean() * abs(residual)
    return dict(
        rate=y.mean(),
        mean=p.mean(),
        bias=p.mean() - y.mean(),
        sd_pred=p.std(),
        slope=slope,
        ece10=ece,
        reliability10=reliability,
        resolution10=resolution,
        loss=-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)),
        variance=np.var(y),
        covariance=np.mean((p - p.mean()) * (y - y.mean())),
        brier=np.mean((y - p) ** 2),
    )


def mixture(a, b, key):
    # Exact extra-minus-core identity. For levels not shared between pools,
    # keep their signed contribution separate from the two common terms.
    x = a.groupby(key).gain.agg(["size", "mean"])
    y = b.groupby(key).gain.agg(["size", "mean"])
    levels = x.index.union(y.index)
    old = x["mean"].reindex(levels)
    new = y["mean"].reindex(levels)
    p = x["size"].reindex(levels, fill_value=0) / len(a)
    q = y["size"].reindex(levels, fill_value=0) / len(b)
    mix = ((q - p) * (old + new) / 2).sum()
    within = ((new - old) * (q + p) / 2).sum()
    missing = b.gain.mean() - a.gain.mean() - mix - within
    return dict(group=key, composition=mix, within=within, unshared=missing)


def contrasts(f, boot, maps):
    shift = f["shift"]
    masks = dict(
        all=f.p > 0,
        CT=f.side == "CT",
        T=f.side == "T",
        big=abs(shift) >= 0.05,
        small=abs(shift) < 0.05,
        down_big=shift <= -0.05,
        up_big=shift >= 0.05,
        shared_map=f["map"].isin(maps),
        moderate=f.p < 0.65,
        early=f.round_clock < 20,
        mid=(f.round_clock >= 40) & (f.round_clock < 70),
        late=f.round_clock >= 70,
        normal_hp=f.hp == "1_100",
        ahead_gear=f.buy == "5000_plus",
        CT_large=(f.side == "CT") & (abs(shift) >= 0.05),
        CT_small=(f.side == "CT") & (abs(shift) < 0.05),
        CT_down_big=f.ct_move == "CT_down_big",
        rest=f.ct_move != "CT_down_big",
    )
    result = {}
    for key, q in masks.items():
        values = f.gain[q]
        count = boot(q)
        samples = np.divide(boot(q * f.gain), count, out=np.full(DRAWS, np.nan), where=count > 0)
        residual = (values - values.mean()).groupby(f.series[q]).sum()
        m = len(residual)
        variance = m / (m - 1) * np.square(residual).sum() / len(values) ** 2
        result[key] = (values.mean(), samples, variance, m, len(values))
    return result


def uncertainty(a, b, core):
    # Complement percentile intervals with a finite-cluster delta-method
    # t approximation and an exploratory simultaneous band across this
    # displayed set of correlated subgroup gaps only, not prior searches.
    rows = []
    z = []
    for key, (mean, draw, v, m, n) in a.items():
        other, draw2, v2, m2, n2 = b[key]
        point = other - mean
        sample = draw2 - draw
        finite = sample[np.isfinite(sample)]
        df = (v + v2) ** 2 / (v**2 / (m - 1) + v2**2 / (m2 - 1))
        width = student.ppf(0.975, df) * np.sqrt(v + v2)
        z.append((sample - point) / finite.std())
        rows.append(
            dict(
                split="extra_minus_" + core,
                scope="uncertainty",
                group=key,
                n=n,
                n_extra=n2,
                series=m,
                extra_series=m2,
                core_gain=mean,
                extra_gain=other,
                gain=point,
                bootstrap_sd=finite.std(),
                **interval(finite),
                t_low=point - width,
                t_high=point + width,
            )
        )
    a = np.asarray(z)
    crit = np.quantile(abs(a[:, np.isfinite(a).all(0)]).max(0), 0.95)
    for row in rows:
        width = crit * row["bootstrap_sd"]
        row.update(band_low=row["gain"] - width, band_high=row["gain"] + width)
    return rows


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    frames = {s: data(d, n, s) for s in ("teams", "maps", "extra")}
    assert not set(frames["teams"].series) & set(frames["extra"].series)
    rows = []
    parts = {}

    keys = [
        "side",
        "map",
        "time",
        "hp",
        "buy",
        "opener",
        "margin",
        "direction",
        "size",
        "ct_move",
        "ct_time",
        "recent",
        "swing",
        "first",
        "result",
    ]
    coverage = {}
    for s, f in frames.items():
        boot = resample(f.series, 1601 if s == "extra" else 1600)
        rows.append(dict(split=s, scope="overall", group="all", **detail(f), **interval(boot(f.gain))))
        for ref in ["p", "q"]:
            rows.append(dict(split=s, scope="calibration", group=ref, **calibration(f, ref)))
        for key in keys:
            for level, v in f.groupby(key):
                rows.append(dict(split=s, scope=key, group=level, **detail(v), weighted=v.gain.sum() / len(f)))
        for key in ["map", "series", "demo"]:
            rows.append(omit(f, s, key))
        for level, q in [
            ("up", f["shift"] > 0),
            ("down", f["shift"] < 0),
            ("within_5pp", abs(f["shift"]) < 0.05),
            ("over_5pp", abs(f["shift"]) >= 0.05),
        ]:
            rows.append(
                dict(split=s, scope="sensitivity", group=level, **detail(f[q]), weighted=f.gain[q].sum() / len(f))
            )
        coverage[s] = contrasts(f, boot, set(frames["extra"]["map"]))
        # Compare gains in short-horizon prediction versus the final outcome.
        for key, mask in dict(
            all=f.p > 0,
            CT=f.side == "CT",
            T=f.side == "T",
            CT_down_big=f.ct_move == "CT_down_big",
            T_down_big=f.ct_move == "T_down_big",
        ).items():
            v = f[mask]
            mass = boot(mask)
            delta = boot(mask * f.edge_gain)[mass > 0] / mass[mass > 0]
            rows.append(
                dict(
                    split=s,
                    scope="five_seconds",
                    group=key,
                    n=len(v),
                    series=v.series.nunique(),
                    gain=v.edge_gain.mean(),
                    old_edge=v.old_edge.mean(),
                    edge=v.edge.mean(),
                    true_edge=np.sign(v.net).mean(),
                    reduced=v.reduced.mean(),
                    reduce_pred=v.reduce_pred.mean(),
                    reduce_base=v.reduce_base.mean(),
                    **interval(delta),
                )
            )
            if key.endswith("down_big"):
                for outcome, g in v.groupby("swing"):
                    rows.append(dict(split=s, scope="downgrade", group=key + "_" + outcome, **detail(g)))
        # Sensitivity to case mix within the largest exploratory driver.
        v = f[f.ct_move == "CT_down_big"]
        for key in ("map", "net", "buy"):
            for name, g in v.groupby(key):
                rows.append(
                    dict(
                        split=s,
                        scope="CT_down_big_" + key,
                        group=str(name),
                        **detail(g),
                        weighted=g.gain.sum() / len(f),
                        mean_gear=g.gear.mean(),
                        mean_hp=g.health.mean(),
                    )
                )
        terms = components(f)
        # Score contrasts on fixed held predictions, no model selection.
        terms.update(
            edge_gain=f.edge_gain,
            total=f.gain,
            alignment=f["align"],
            positive=f.gain.clip(lower=0),
            negative=f.gain.clip(upper=0),
        )
        for ref in ["base", "base_5_action", "base_5_peer_aim", "base_5_opening", "single5", "base_2_full"]:
            terms["over_" + ref] = (f.y - f[ref]) ** 2 - (f.y - f.q) ** 2
        parts[s] = {k: (np.mean(v), boot(v)) for k, v in terms.items()}
        # Recompute conditional class means and base rates in every draw.
        bias = 2 * boot(f.y - f.p) * boot(f["shift"])
        aligned = boot(f["align"])
        across = np.zeros(DRAWS)
        for v in f.swing.unique():
            q = f.swing == v
            mass = boot(q)
            across += 2 * boot(q * f["shift"]) * boot(q * (f.y - f.p)) / np.where(mass > 0, mass, 1)
        for key, val in dict(mean_bias=bias, between_net=across - bias, within_net=aligned - across).items():
            parts[s][key] = (parts[s][key][0], val)
        np.testing.assert_allclose(
            bias + parts[s]["between_net"][1] + parts[s]["within_net"][1] - boot(f.penalty), boot(f.gain), atol=1e-12
        )
        for k, (point, samples) in parts[s].items():
            rows.append(dict(split=s, scope="account", group=k, gain=point, **interval(samples)))
    for core in ["teams", "maps"]:
        rows.extend(uncertainty(coverage[core], coverage["extra"], core))
        for k, (v, b) in parts["extra"].items():
            u, a = parts[core][k]
            rows.append(dict(split="extra_minus_" + core, scope="gap", group=k, gain=v - u, **interval(b - a)))
        for key in keys + ["map_side_time"]:
            rows.append(
                dict(split="extra_minus_" + core, scope="mixture", **mixture(frames[core], frames["extra"], key))
            )
    out = pd.DataFrame(rows)
    source = pd.read_csv(OUT / "exactchain.csv")
    for task, ref, scope in [("edge", "base", "five_seconds"), ("win", "economy", "overall")]:
        baseline = source[
            (source.task == task) & (source.ref == ref) & (source.model == "base_5_full") & (source.scope == "half")
        ].set_index("split")
        current = out[(out.scope == scope) & (out.group == "all")].set_index("split")
        np.testing.assert_allclose(current.gain, baseline.loc[current.index].gain, atol=1e-8)
    out.to_csv(OUT / "exactgap.csv", index=False, float_format="%.9g")
    print(out.query("scope=='overall'").dropna(axis=1).round(6).to_string(index=False))
    print(out.query("scope=='gap' and split=='extra_minus_teams'").dropna(axis=1).round(6).to_string(index=False))


if __name__ == "__main__":
    main()
