"""Tupelo. Does valuing who can still fall improve post-injury win odds?

Fixed primary: strict all-injury Brier of Blend vs Salal Winner. Forecast
the injured side's win 16 ticks after fresh firearm damage. Average Winner
and Tree equally. Reference +16 sample and archived forecasts from Salal.
For 96 already ended rounds retain the anchor unchanged in every model,
without using the settled result. No other selection on later survival.
Winner available on strict; other folds use Salal Direct as their anchor.
Also compare Direct on strict, direct blend and the same Tree with stale
focal risk forecasts. All refits are development-only and overlap.

For each outer training fold fit a logistic prior from regular preplant
clocks, evaluating its roster, health and gear terms on the +16 snapshot.
Fit two injury models on that offset, using site pressure, recent actions,
wound severity, and threats seen from the injured side. Direct has no
future terms. Tree prices the additional loss of the victim, shooter,
any other injured-side survivor and any other shooter-side survivor by
+128. The fitted loss prices depend on current strength, last survivors
and which losses would remove the final player. Predict all sixteen
combinations. Their masses use archived held Salal Full forecasts for
victim and shooter death and two fitted logistic bystander hazards.
No held predictions used in training. The product assumption can give
implausible combinations and collapses multiple bystander casualties.
Stale freezes motion and sight at injury only for Salal focal death risks.

Secondary controls. Roster updates the offset for side, time, count
and resources. Site adds injury fields, recent response and site pressure.
Focal adds only the victim and attacker tactical summaries. Quiet drops
the four action flags for each role but retains the initial response
flag and estimated sight. Home trains the same prior on injury snapshots
instead of regular rows. Only the strict transfer excludes map, clubs
and event together. No player IDs are inputs. Stand-ins across different
clubs are not explicitly excluded.

A fixed-prediction paired bootstrap resamples whole series. First counts
one earliest injury per round (row order breaks ties). Open excludes
already resolved rounds. Estimated potential lines are spectator evidence,
not proof of perception or causal influence. Selection history and model
refit uncertainty are outside the intervals.
"""

import numpy as np
import pandas as pd
from aldernet16 import folds
from balsavalue16 import design
from cedarview16 import first
from history16 import OUT, development
from inletrole16 import common, fit, intercept
from salalbank16 import FILE
from scipy.special import expit
from sumacbuy16 import evaluate
from tidehelp16 import pressure

BITS = (np.arange(16)[:, None] >> np.arange(4)) & 1


def setup():
    d, h = development()[:2]
    with np.load(FILE) as f:
        t = dict(f)
    r = t["r"]
    n = len(r)
    y = t["won"].astype(float)
    live = t["alive"][:, :, 2]
    row = np.arange(n)
    victim = t["hero"]
    shooter = t["threat"]
    subject = np.eye(10, dtype=bool)[victim] | np.eye(10, dtype=bool)[shooter]
    other = live & ~subject
    acts = t["pos"][:, :, 5].astype(float)
    acts[:, :, 5] *= live
    x = acts[row[:, None], t["order"]]
    clock = t["context"][:, 1] * 90 + 0.25
    arena = pd.get_dummies(d["map"]).to_numpy(float)

    def body(p, age, m):
        a, b = common(p, age, np.zeros((len(p), 2, 10)), np.zeros((len(p), 10), bool), m)
        return a[:, :b]

    prior = body(h[:, -1], d.seconds.to_numpy(), arena)
    exact = body(x, clock, arena[r])
    side = np.where(t["j"] < 5, 1.0, -1.0)
    np.testing.assert_array_equal(y, (d.win.to_numpy()[r] > 0) == (side > 0))
    geo = pressure(d, r, x)
    late = np.exp((clock.clip(max=115) - 115) / 18.0)
    count = live.reshape(n, 2, 5).sum(2)
    hp, armor, equip = acts[:, :, 5:8].transpose(2, 0, 1)

    def pool(a):
        return (live * a).reshape(n, 2, 5).sum(2)

    core = np.c_[
        count,
        pool(hp),
        pool(armor),
        pool(equip),
        pool(equip >= 3000),
        count == 1,
        side,
        late * side,
        late,
        count[:, 0] - count[:, 1],
        t["context"][:, 2:],
        t["first"] <= 16,
    ]
    # Worst immediate opposing ray and best counter ray. Salal geometry
    # fields mask smoke, estimated FOV and flash for the view channels.
    opp = (np.arange(10) // 5)[:, None] != (np.arange(10) // 5)
    valid = live[:, :, None] & live[:, None, :] & opp
    g = t["geom"][:, -1]
    now = g[:, :, :, [0, 3, 5, 6, 7]] * valid[:, :, :, None]
    old = t["geom"][:, 3, :, :, 6] * valid
    incoming = now.max(1)
    out = now.max(2)
    seen = now[:, :, :, 3]
    first_fire = t["signal"][:, :, -2:, :4].max(2)
    risk = (
        np.concatenate(
            [incoming, out, (seen.max(1) - old.max(1))[:, :, None], first_fire, acts[:, :, [5, 7, 8, 9, 14]]], 2
        )
        * live[:, :, None]
    )
    focal = np.c_[risk[row, victim], risk[row, shooter]]
    away = (risk * other[:, :, None]).reshape(n, 2, 5, -1).max(2).reshape(n, -1)
    info = np.c_[core, geo, geo * late[:, None], focal, away]
    dim = core.shape[1]
    start = 1 + dim + 2 * geo.shape[1]
    cols = np.arange(1 + info.shape[1])
    columns = dict(
        roster=cols[: dim - 2],
        site=cols[:start],
        focal=cols[: start + focal.shape[1]],
        quiet=cols[(cols < start) | ~np.isin((cols - start) % risk.shape[-1], np.arange(11, 15))],
    )
    dying = (t["dt"] > 16) & (t["dt"] <= t["end"][:, None]) & live
    flag = np.c_[live[row, victim], live[row, shooter], other.reshape(n, 2, 5).any(2)]
    label = np.c_[dying[row, victim], dying[row, shooter], (dying & other).reshape(n, 2, 5).any(2)]
    assert not (label & ~flag).any()
    assert (live.any(1) == (t["end"] > 16)).all()
    regular = h[:, -1, :, 13].max(1) == 0
    print("clocks", n, "open", live.any(1).sum(), "losses", label.sum(0), flush=True)
    return dict(
        t=t,
        columns=columns,
        d=d,
        r=r,
        y=y,
        ready=live.any(1),
        prior=prior,
        exact=exact,
        side=side,
        info=info,
        count=count,
        flag=flag,
        label=label,
        pre=regular,
        unit=pool(equip) / count.clip(1) / 5000,
    )


def read(z, s, key):
    with np.load(OUT / f"salalnet-{s}-{key}-local.npz") as f:
        for k in ("r", "e"):
            np.testing.assert_array_equal(f[k], z["t"][k])
        return f["pred"].astype(float)


def price(z, ix, events):
    # events [n,4] including observed losses on training rows only.
    a, b, c, d = events.T
    count = z["count"][ix]
    left, right = count.T
    lo = a + c
    hi = b + d
    diff = hi - lo
    delta = left - right
    power = z["unit"][ix]
    return np.c_[
        4 * diff,
        2 * (b - a),
        2 * (d - c),
        2 * (hi + lo),
        4 * (hi / right.clip(1) - lo / left.clip(1)),
        2 * (hi * power[:, 1] - lo * power[:, 0]),
        4 * ((hi == right).astype(float) - (lo == left)),
        delta * (hi + lo),
        2 * (a * b),
        2 * (c * d),
    ]


def model(z, s):
    full = read(z, s, "full")
    direct = read(z, s, "direct")[:, 16]
    anchor = read(z, s, "winner")[:, 16] if s == "strict" else direct
    hazards = {}
    for k, p in dict(tree=full, stale=read(z, s, "stale")).items():
        hazards[k] = np.c_[p[:, 17], p[:, 13:16].sum(1)].clip(0, 1) * z["flag"][:, :2]
    d = z["d"]
    r = z["r"]
    y = z["y"]
    ok = z["ready"]
    pred = {
        k: anchor.copy()
        for k in ("prior", "direct", "tree", "stale", "constant", "home", "roster", "site", "quiet", "focal")
    }
    assigned = np.zeros(len(r))
    for tr, te in zip(*folds(d, np.arange(len(d)), s), strict=True):
        a = tr[r] & ok
        b = te[r] & ok
        if not b.any():
            continue
        assigned[b] += 1
        assert not set(d.series[tr]) & set(d.series[te]) or s == "maps"
        if s == "strict":
            for col in ("map", "event", "series"):
                assert not set(d[col][tr]) & set(d[col][te])
            clubs = d.pair.str.split("|", regex=False)
            assert not set(clubs[tr].explode()) & set(clubs[te].explode())
        base = tr & z["pre"]
        mu = z["prior"][base].mean(0)
        sd = z["prior"][base].std(0).clip(0.05)
        u = intercept(((z["prior"][base] - mu) / sd).clip(-5, 5))
        coef = fit(u, d.win.to_numpy(float)[base], 100)

        def offset(i, mu=mu, sd=sd, coef=coef):
            return (intercept(((z["exact"][i] - mu) / sd).clip(-5, 5)) @ coef) * z["side"][i]

        pre = offset(a)
        test = offset(b)
        pred["prior"][b] = expit(test)
        x = intercept(design(z["info"], a))
        main = fit(x[a], y[a], 300, pre)
        pred["direct"][b] = expit(test + x[b] @ main)

        if s == "strict":
            home = design(z["exact"], a)
            source = fit(intercept(home[a]), d.win.to_numpy(float)[r[a]], 100)
            baseline = intercept(home) @ source * z["side"]
            pred["home"][b] = expit(baseline[b] + x[b] @ fit(x[a], y[a], 300, baseline[a]))
        for variant in ("roster", "site", "focal", "quiet"):
            if s != "strict" and variant in ("quiet", "focal"):
                continue
            base_x = x[:, z["columns"][variant]]
            pred[variant][b] = expit(test + base_x[b] @ fit(base_x[a], y[a], 300, pre))
        ex = price(z, a, z["label"][a].astype(float))
        coef = fit(np.c_[x[a], ex], y[a], 300, pre)
        pivot = test + x[b] @ coef[: x.shape[1]]
        payoff = np.column_stack(
            [expit(pivot + price(z, b, np.broadcast_to(bits, (b.sum(), 4))) @ coef[x.shape[1] :]) for bits in BITS]
        )
        other = np.zeros((b.sum(), 2))
        rate = np.zeros(4)
        for j in range(4):
            use = a & z["flag"][:, j]
            label = z["label"][use, j].astype(float)
            rate[j] = label.mean()
            if j >= 2:
                beta = fit(x[use], label, 200)
                other[:, j - 2] = expit(x[b] @ beta) * z["flag"][b, j]
        risk = {k: np.c_[v[b], other] for k, v in hazards.items()}
        risk["constant"] = rate * z["flag"][b]
        for name, v in risk.items():
            law = np.prod(np.where(BITS[None], v[:, None, :], 1.0 - v[:, None, :]), 2)
            np.testing.assert_allclose(law.sum(1), 1.0)
            pred[name][b] = (law * payoff).sum(1)
    np.testing.assert_array_equal(assigned, ok)
    return dict(
        anchor=anchor, neural=direct, **pred, blend=0.5 * (pred["tree"] + anchor), plain=0.5 * (pred["direct"] + anchor)
    )


def main():
    z = setup()
    t = z["t"]
    r = z["r"]
    frame = z["d"].iloc[r].reset_index(drop=True)
    rows = []
    for s in ("strict", "teams", "maps"):
        p = model(z, s)
        np.savez(
            OUT / f"tupelovalue-{s}-local.npz",
            r=r,
            e=t["e"],
            ready=z["ready"],
            **{k: v for k, v in p.items() if k not in ("home", "quiet", "focal") or s == "strict"},
        )
        scopes = dict(
            all=np.arange(len(r)), first=first(r, t["clock"], -np.arange(len(r))), open=np.flatnonzero(z["ready"])
        )
        for name, ix in scopes.items():
            tests = [
                ("anchor", "blend"),
                ("plain", "blend"),
                ("direct", "tree"),
                ("anchor", "direct"),
                ("anchor", "tree"),
                ("constant", "tree"),
                ("stale", "tree"),
                ("prior", "tree"),
                ("anchor", "plain"),
            ]
            tests += [
                ("prior", "direct"),
                ("prior", "roster"),
                ("roster", "site"),
                ("site", "direct"),
                ("roster", "direct"),
            ]
            if s == "strict":
                tests += [("neural", "blend"), ("home", "direct"), ("focal", "direct"), ("quiet", "direct")]
            evaluate(
                rows,
                s,
                "injury",
                name,
                frame.iloc[ix].reset_index(drop=True),
                z["y"][ix],
                {k: v[ix] for k, v in p.items()},
                tests,
                np.ones(len(ix)),
            )
            for row in rows[-len(tests) :]:
                if name == "all" or (row["ref"] == "anchor" and row["model"] == "blend"):
                    print(
                        s,
                        name,
                        row["ref"],
                        row["model"],
                        *(round(row[k], 8) for k in ("base", "score", "gain", "low", "high")),
                        flush=True,
                    )
    pd.DataFrame(rows).to_csv(OUT / "tupelovalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
