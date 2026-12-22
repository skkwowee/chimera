"""Willowfin. Forecast injured-side round victory at the original injury tick.

Primary fixed before scoring. Strict equal-episode Brier of Half versus
Objective on every Salal impact. Half averages Objective and expected
injured-side win conditional on team casualty counts in the following
128 ticks. Price those counts in each legal outer training fold with
nonlinear terms for last players, strength balance and attrition. Integrate
the full held Viburnumstart Joint distribution over 1024 possible loss
sets. No held forecasts enter fitting. No +8 or +16 telemetry, response
or survival gate at inference. The instantaneous hit and any death at its
tick are known and excluded from potential subsequent losses. The primary
preplant sample requires a living shooter and support for the victim.
Estimates are spectator forecasts, not causal effects or perception claims.

At both stages regular preplant clocks supply a training-only roster,
economy and time prior. Roster adapts it to the impact. Context adds
static site pressure, live aim, potential sight, recent fire, damage
and exposure change over the last 16 ticks. Objective adds exact C4
inventory, zone, drawn item, defuse kits and defender pressure at the
closer site by estimated route, as in Ulmus. Wrong preserves team status
while rotating carrier geometry. A missing carrier has unknown ground
location. The drawn C4 need not imply a plant attempt.

Product holds the same individual death marginals but discards their
dependence. Strict Unary and Still substitute other frozen impact heads.
Pure omits the blend. Role adds HP, equipment, carrier, defender kit and
shooter/victim loss terms centered within the surviving side. Rotated
changes identities by cycling these role prices within live teammates,
keeping predicted joint casualties and both count distributions fixed.

Strict removes shared tournament, teams and map. Clean also removes any
demo with a player in the test demo, from both fitting stages. Teams
allows shared maps. Maps allows shared teams and series. Overlapping
exploratory development panels. Series bootstrap intervals omit training
and search uncertainty. First takes the earliest eligible injury per
round, ties to row order. Archive bit j means loss of Salal slot j,
injured side first. Price is a probability, not a logit.
"""

import numpy as np
import pandas as pd
from aldernet16 import folds
from balsavalue16 import design
from cedarview16 import first
from fireclock16 import DemoParser, sources
from gapfresh16 import rotate
from grovegrid16 import routes
from history16 import OUT, development
from inletrole16 import common, fit, intercept
from salalbank16 import FILE
from scipy.special import expit
from sumacbuy16 import evaluate
from tidehelp16 import pressure
from ulmusvalue16 import objective, offset
from viburnumstart16 import START, path, splits
from viburnumvalue16 import BITS, LEFT, RIGHT, count_grid, counts, mass
from zones16 import ZONE

CACHE = OUT / "willowfinvalue-impact-local.npz"


def parse():
    with np.load(FILE) as f:
        r = f["r"]
        tick = f["clock"]
        order = f["order"]
        live = f["alive"][:, :, 0]
        hp = f["pos"][:, :, 3, 5]
    d = development()[0]
    names = d.series.astype(str) + "/" + d.demo
    codes, keys = pd.factorize(names)
    ix = np.arange(len(r))[:, None]
    expected = hp[ix, order]
    ready = live.any(1)
    fields = np.zeros((len(r), 10, 4), bool)
    slots = {}
    jobs = {k: p for p, k in sources() if k in keys}
    assert len(jobs) == len(keys) == 83
    for m, k in enumerate(keys):
        with np.load(OUT / "smokecenters_local" / (k.replace("/", "_") + ".npz")) as f:
            bounds = f["rounds"]
        starts = bounds[:, 0]
        sel = np.where((codes[r] == m) & ready)[0]
        start = starts[d["round"].to_numpy()[r[sel]] - 1]
        tab = DemoParser(str(jobs[k])).parse_ticks(
            ["team_num", "health", "inventory", "active_weapon_name", ZONE, "has_defuser"],
            ticks=np.unique(np.r_[starts, tick[sel]]).tolist(),
        )
        tab = tab[tab.team_num.isin([2, 3])].set_index(["tick", "steamid"])
        tab["carry"] = tab.inventory.apply(lambda items: isinstance(items, list) and "C4 Explosive" in items)
        tab["equipped"] = tab.active_weapon_name.fillna("").str.lower().isin(["c4 explosive", "c4"])
        slots[k] = set()
        for s in starts:
            f = tab.loc[s]
            ids = [j for team in (2, 3) for j in sorted(f.index[(f.team_num == team) & (f.health > 0)])]
            assert len(ids) == 10
            slots[k].update(ids)
            idx = sel[start == s]
            if not len(idx):
                continue
            sub = tab.reindex(pd.MultiIndex.from_product([tick[idx], ids]))
            np.testing.assert_array_equal(sub.health.to_numpy(dtype=float, na_value=0).reshape(-1, 10), expected[idx])
            fields[idx] = (
                sub[["carry", "equipped", ZONE, "has_defuser"]].to_numpy(dtype=bool, na_value=False).reshape(-1, 10, 4)
            )
        assert 0 not in slots[k] and len(slots[k]) == 10
        if m % 5 == 0:
            print("parsed", m + 1, flush=True)
    overlap = np.array([[len(slots[k] & slots[l]) for l in keys] for k in keys])
    np.savez(CACHE, r=r, tick=tick, fields=fields, overlap=overlap, codes=codes)


def context(z, h):
    # Select only the impact and the preceding 16 ticks for this head.
    d, t, r = z["d"], z["t"], z["r"]
    n = len(r)
    row = np.arange(n)
    live = t["live"]
    pos = t["pos"][:, :, 3].astype(float)
    pos[:, :, 5] *= live
    clock = np.rint(t["context"][:, 1].astype(float) * 90 * 64) / 64
    x = pos[row[:, None], t["order"]]
    side = np.where(t["j"] < 5, 1.0, -1.0)
    arena = pd.get_dummies(d["map"]).to_numpy(float)

    def body(p, age, m):
        a, b = common(p, age, np.zeros((len(p), 2, 10)), np.zeros((len(p), 10), bool), m)
        return a[:, :b]

    z["prior"] = body(h[:, -1], d.seconds.to_numpy(), arena)
    z["exact"] = body(x, clock, arena[r])
    z["side"] = side
    z["pre"] = h[:, -1, :, 13].max(1) == 0
    z["clock"] = clock
    geo = pressure(d, r, x)
    late = np.exp((clock.clip(max=115) - 115) / 18.0)
    count = live.reshape(n, 2, 5).sum(2)
    hp, armor, gear = pos[:, :, 5:8].transpose(2, 0, 1)

    def pool(v):
        return (live * v).reshape(n, 2, 5).sum(2)

    roster = np.c_[
        count,
        pool(hp),
        pool(armor),
        pool(gear),
        pool(gear >= 3000),
        count == 1,
        side,
        late * side,
        late,
        count[:, 0] - count[:, 1],
        t["context"][:, 2:],
    ]
    valid = live[:, :, None] & live[:, None, :] & ((np.arange(10) // 5)[:, None] != np.arange(10) // 5)
    now = t["geom"][:, 3][:, :, :, [0, 3, 5, 6, 7]] * valid[:, :, :, None]
    old = t["geom"][:, 1, :, :, 6] * valid
    fire = t["signal"][:, :, 2:4, :4].max(2)
    risk = (
        np.concatenate(
            [
                now.max(1),
                now.max(2),
                (now[:, :, :, 3].max(1) - old.max(1))[:, :, None],
                fire,
                pos[:, :, [5, 7, 8, 9, 14]],
            ],
            2,
        )
        * live[:, :, None]
    )
    focal = np.c_[risk[row, t["hero"]], risk[row, t["threat"]]]
    pair = t["roles"][:, :, :2].any(2)
    away = (risk * (~pair)[:, :, None]).reshape(n, 2, 5, -1).max(2).reshape(n, -1)
    info = np.c_[roster, geo, geo * late[:, None], focal, away]
    z["count"] = count
    z["source"] = dict(roster=roster, context=info)
    z["dist"] = routes(d, r, x[:, None])[:, 0].transpose(0, 2, 1)


def setup():
    if not CACHE.exists():
        parse()
    d, h = development()[:2]
    with np.load(FILE) as f:
        t = dict(f)
    r = t["r"]
    live = t["live"]
    np.testing.assert_array_equal(live, t["alive"][:, :, 0])
    np.testing.assert_array_equal(live, t["pos"][:, :, 3, 5] > 0)
    z = dict(d=d, r=r, t=t, y=t["won"].astype(float))
    context(z, h)
    with np.load(CACHE) as f:
        np.testing.assert_array_equal(r, f["r"])
        np.testing.assert_array_equal(t["clock"], f["tick"])
        z["overlap"], z["codes"] = f["overlap"], f["codes"]
        fields = f["fields"]
    np.testing.assert_array_equal(pd.factorize(d.series.astype(str) + "/" + d.demo)[0], z["codes"])
    ii = np.arange(len(r))[:, None]
    real = live[ii, t["order"]]
    for key in ("objective", "wrong"):
        status, where = objective(real, z["dist"], z["clock"], fields, key == "wrong")
        z["source"][key] = np.c_[z["source"]["context"], np.c_[status, where] * z["side"][:, None]]
    carry, _, _, kit = fields[ii, t["order"]].transpose(2, 0, 1) & live[None]
    z["carried"] = carry.any(1)
    z["fatal"] = ~live[np.arange(len(r)), t["hero"]]
    z["peer"] = np.where(live, rotate(live), np.arange(10))
    np.testing.assert_array_equal(np.sort(z["peer"]).ravel(), np.tile(np.arange(10), len(r)))

    def cent(v):
        avg = (v * live).reshape(len(r), 2, 5).sum(2) / z["count"].clip(1)
        return 3 * (v - np.repeat(avg, 5, axis=1)) * live * np.repeat([-1.0, 1.0], 5)

    pos = t["pos"][:, :, 3]
    z["unit"] = np.stack(
        [
            cent(pos[:, :, 5] / 100.0),
            cent(pos[:, :, 7] / 5000.0),
            cent(carry),
            cent(kit),
            cent(t["roles"][:, :, 0]),
            cent(t["roles"][:, :, 1]),
        ],
        2,
    )
    with np.load(START) as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        losses = f["killer"] < 6
    np.testing.assert_array_equal(losses, live & (t["dt"] <= 128))
    z["loss"] = losses.astype(float)
    print(len(r), "clocks, held/fatal", z["carried"].sum(), z["fatal"].sum(), flush=True)
    return z


def load(t, s, key):
    with np.load(path(s, key)) as f:
        for k in ("r", "e"):
            np.testing.assert_array_equal(f[k], t[k])
        p = f["pred"].astype(float)
    law = p[:, :1024]
    law /= law.sum(1)[:, None]
    assert not np.any((law @ BITS)[~t["live"]] > 1.0e-8)
    return law, p[:, -1]


def panel(z, s):
    d, r, t, y = z["d"], z["r"], z["t"], z["y"]
    n = len(r)
    law, graph = load(t, s, "joint")
    pred = {"graph": graph}
    pred.update({k: np.full(n, np.nan) for k in [*z["source"], "prior", "role", "rotated"]})
    prices = np.zeros((n, 1024), "f")
    a, b = splits(d, t, s)
    train, test = folds(d, np.arange(len(d)), "strict" if s == "clean" else s)
    live = t["live"]
    assert live.any(1).all()
    loss = z["loss"]
    terms = counts(z["count"], loss[:, :5].sum(1), loss[:, 5:].sum(1))
    personal = (loss[:, :, None] * z["unit"]).sum(1)
    hit = np.zeros(n)
    for j, (tr, te) in enumerate(zip(train, test, strict=True)):
        if s == "clean":
            ids = z["codes"]
            shared = z["overlap"][np.unique(ids[te])].max(0)[ids] > 0
            tr = tr & ~shared
        u = tr[r]
        v = te[r]
        np.testing.assert_array_equal(u, a[j])
        np.testing.assert_array_equal(v, b[j])
        hit[v] += 1
        pre = offset(z, tr, False)
        pred["prior"][v] = expit(pre[v])
        for k in ("roster", "context", "wrong", "objective"):
            x = intercept(design(z["source"][k], u))
            beta = fit(x[u], y[u], 300, pre[u])
            pred[k][v] = expit(pre[v] + x[v] @ beta)
        # Last x is Objective. No observed mask is accessed on v.
        grid = count_grid(z["count"][v])
        for role in (False, True):
            size = personal.shape[1] if role else 0
            beta = fit(np.c_[x[u], terms[u], personal[u, :size]], y[u], 300, pre[u])
            wage = grid @ beta[x.shape[1] : x.shape[1] + terms.shape[1]]
            index = (LEFT + 6 * RIGHT).astype(int)
            base = (pre[v] + x[v] @ beta[: x.shape[1]])[:, None] + wage[:, index]
            if not role:
                prices[v] = expit(base)
            else:
                slot = z["unit"][v] @ beta[-size:]
                for k in ("role", "rotated"):
                    if k == "rotated":
                        slot = slot[np.arange(v.sum())[:, None], z["peer"][v]]
                    conditional = expit(base + slot @ BITS.T)
                    pred[k][v] = 0.5 * (pred["objective"][v] + (conditional * law[v]).sum(1))
    np.testing.assert_array_equal(hit, np.ones(n))

    def evaluate_law(q):
        return np.einsum("ij,ij->i", q, prices)

    pred["pure"] = evaluate_law(law)
    pred["half"] = 0.5 * (pred["objective"] + pred["pure"])
    pred["product"] = 0.5 * (pred["objective"] + evaluate_law(mass(law @ BITS)))
    if s == "strict":
        for key in ("unary", "still"):
            pred[key] = 0.5 * (pred["objective"] + evaluate_law(load(t, s, key)[0]))
    assert all(np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1 for p in pred.values())
    dest = OUT / f"willowfinvalue-{s}-local.npz"
    fields = dict(r=r, e=t["e"], price=prices, **pred)
    if dest.exists():
        with np.load(dest) as f:
            for key, v in fields.items():
                np.testing.assert_array_equal(v, f[key])
    else:
        np.savez(dest, **fields)
    return pred


def main():
    z = setup()
    frame = z["d"].iloc[z["r"]].reset_index(drop=True)
    rows = []
    k = np.arange(len(frame))
    scopes = dict(
        all=k,
        first=first(z["r"], z["t"]["clock"], -k),
        held=k[z["carried"]],
        fatal=k[z["fatal"]],
        survived=k[~z["fatal"]],
        late=k[z["clock"] >= 90],
    )
    for s in ("strict", "clean", "teams", "maps"):
        pred = panel(z, s)
        for key, idx in scopes.items():
            tests = [("objective", "half"), ("product", "half"), ("half", "role")]
            if key in ("all", "first"):
                tests.extend(
                    [
                        ("prior", "roster"),
                        ("roster", "context"),
                        ("context", "objective"),
                        ("wrong", "objective"),
                        ("roster", "half"),
                        ("graph", "half"),
                        ("half", "pure"),
                        ("rotated", "role"),
                    ]
                )
                if s == "strict":
                    tests.extend([("unary", "half"), ("still", "half")])
            evaluate(
                rows,
                s,
                "impact",
                key,
                frame.iloc[idx].reset_index(drop=True),
                z["y"][idx],
                {k: v[idx] for k, v in pred.items()},
                tests,
                np.ones(len(idx)),
            )
            for row in rows[-len(tests) :]:
                if key == "all" or row["ref"] == "objective":
                    print(
                        s,
                        key,
                        len(idx),
                        row["ref"],
                        row["model"],
                        *(round(row[a], 8) for a in ("base", "score", "gain", "low", "high", "base_ece", "ece")),
                        flush=True,
                    )
    pd.DataFrame(rows).to_csv(OUT / "willowfinvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
