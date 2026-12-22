"""Ulmus. Can exact objective state add to +16 injury round forecasts?

Fixed primary: Strict all-injury Brier, Objective vs Tupelo Direct. Add
observed inventory and distances to the injury update with identical
regular-clock prior, folds, training rows and penalty. Use Salalbank
order, injured-side perspective and time. Keep the prior study's held
forecast unchanged for 96 already-ended rounds. No held forecasts or
out-of-fold outcomes enter fitting. Only exploratory development folds.
Strict excludes held event, teams and map. Teams can share map, maps
can share teams and series. Open is unresolved at +16. First is one
earliest episode per round. Intervals resample series with forecasts
fixed and omit model selection uncertainty.

C4 inventory, active item, in-zone flag and CT kits are sampled exactly
at +16. Alive masks use the observed death log at that tick. A selected
C4 need not signal a plant attempt. No inferred ground location for
a dropped bomb. Estimate arrival for the current carrier and all living
players by path to two approximate radar footprints. Use directed nav
distance with a straight-line fallback as in Grovegrid. Model defender
access, kit pressure and support around the nearer carrier site. Deadline
uses 220 units/s and a 3.2s plant allowance. All distances are estimates.

Status uses team kit counts, C4 presence, drawn and zone flags. Wrong
retains those same facts while rotating only the carrier assignment
among surviving attackers for pressure features. Transfer also adds C4
features at regular preplant clocks, refitting that prior before updating
at the injury. Audit strict overlap from player identifiers at freeze by
demo. Keep only a private count matrix, never player IDs in predictions.
Where a player appears for distinct clubs, Clean refits after dropping
all such training demos from both stages. Overlap_n counts live clocks in the current scope whose strict fold has
any such overlap. Other overlap columns count demos and demo pairs across
all strict folds. These diagnostics only apply to strict. The comparisons there
are restricted to unresolved clocks, avoiding the inherited anchor.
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
from inletrole16 import fit, intercept
from salalbank16 import FILE
from scipy.special import expit
from sumacbuy16 import evaluate
from tupelovalue16 import setup
from zones16 import ZONE

CACHE = OUT / "ulmusvalue-local.npz"


def parse():
    with np.load(FILE) as f:
        r = f["r"]
        tick = f["clock"] + 16
        order = f["order"]
        live = f["alive"][:, :, 2]
        hp = f["pos"][:, :, -1, 5]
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


def objective(live, route, clock, fields, wrong=False):
    hand, active, zone, kit = fields.transpose(2, 0, 1) & live[None]
    assert not hand[:, 5:].any() and hand.sum(1).max() <= 1
    held = hand.any(1)
    drawn = (active & hand).any(1)
    inside = (zone & hand).any(1)
    left = (115 - clock).clip(0)
    late = np.exp(-left / 18)
    base = np.c_[held, drawn, inside, inside & drawn, kit.sum(1), kit.any(1), late * held, late * inside]
    n = len(held)
    ii = np.arange(n)
    if wrong:
        peer = rotate(live)
        hand = hand[ii[:, None], peer] & live
        np.testing.assert_array_equal(hand.sum(1), held)
    path = (hand[:, None] * route).sum(2)
    selected = path.argmin(1)
    gap = path.min(1)
    slack = left - gap / 220 - 3.2
    reach = np.exp(-gap / 700)
    pos = route[ii, selected]
    support = np.exp(-pos / 700) * live
    nearest_ct = np.where(live[:, 5:], pos[:, 5:], 6000.0).min(1)
    defenders = support[:, 5:].sum(1)
    allies = (support * ~hand)[:, :5].sum(1)
    shield = (kit * support).sum(1)
    race = np.tanh((nearest_ct - gap) / 550.0)
    late_risk = expit(-slack / 2.0)
    pressure = np.c_[
        reach,
        reach * late,
        late_risk,
        late_risk * reach,
        race,
        defenders,
        allies,
        shield,
        reach * shield,
        reach * race,
        reach * (allies - defenders),
        reach * kit.any(1),
    ]
    return base, pressure * held[:, None]


def inputs(z):
    if not CACHE.exists():
        parse()
    d = z["d"]
    r = z["r"]
    t = z["t"]
    with np.load(CACHE) as f:
        np.testing.assert_array_equal(f["r"], r)
        np.testing.assert_array_equal(f["tick"], t["clock"] + 16)
        fields = f["fields"]
        z["codes"] = f["codes"]
        z["overlap"] = f["overlap"]
    np.testing.assert_array_equal(z["codes"], pd.factorize(d.series.astype(str) + "/" + d.demo)[0])
    order = t["order"]
    live = t["alive"][np.arange(len(r))[:, None], order, 2]
    pos = t["pos"][np.arange(len(r))[:, None], order, 5]
    route = routes(d, r, pos[:, None])[:, 0].transpose(0, 2, 1)
    clock = t["context"][:, 1] * 90 + 0.25
    base, full = objective(live, route, clock, fields)
    wrong = objective(live, route, clock, fields, True)[1]
    z["carried"] = base[:, 0] > 0
    z["zone"] = base[:, 2] > 0
    z["late"] = clock >= 90
    z["holdings"] = base
    z["role"] = dict(status=base, objective=np.c_[base, full], wrong=np.c_[base, wrong])
    print("held active zone", base[:, :3].sum(0), "late", z["late"].sum(), flush=True)

    def current(name):
        return np.load(OUT / f"{name}-local.npy", mmap_mode="r")[:, -1] > 0

    with np.load(OUT / "radargrid-local.npz") as f:
        valid = f["live"]
        dist = f["dist"][:, :, -1, :, 0]
    active = np.zeros_like(valid)
    with np.load(OUT / "quaygrid-local.npz") as f:
        np.testing.assert_array_equal(np.flatnonzero(z["pre"]), f["r"])
        active[f["r"]] = f["x"][:, :, 0] > 0
    regular = np.stack([current("inventory")[:, :, 0], active, current("zones"), current("kits")], axis=2)
    status, dynamic = objective(valid, dist, d.seconds.to_numpy(), regular)
    z["reg"] = np.c_[status, dynamic]


def offset(z, legal, transfer):
    train = legal & z["pre"]
    raw = z["prior"]
    here = z["exact"]
    if transfer:
        raw = np.c_[raw, z["reg"]]
        here = np.c_[here, z["role"]["objective"]]
    mu = raw[train].mean(0)
    sd = raw[train].std(0).clip(0.05)
    u = intercept(((raw[train] - mu) / sd).clip(-5, 5))
    beta = fit(u, z["d"].win.to_numpy(float)[train], 100)
    return (intercept(((here - mu) / sd).clip(-5, 5)) @ beta) * z["side"]


def estimate(z, s, clean=False):
    r = z["r"]
    d = z["d"]
    ok = z["ready"]
    with np.load(OUT / f"tupelovalue-{s}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        np.testing.assert_array_equal(f["e"], z["t"]["e"])
        base = f["direct"]
    book = {
        k: base.copy()
        for k in (["context", "objective"] if clean else ["context", "objective", "status", "wrong", "transfer"])
    }
    seen = np.zeros(len(r))
    codes = z["codes"]
    omitted = []
    omit = np.zeros(len(r), bool)
    for tr, te in zip(*folds(d, np.arange(len(d)), s), strict=True):
        b = te[r] & ok
        if not b.any():
            continue
        if s == "strict":
            blocked = z["overlap"][np.unique(codes[te])].max(0)[codes] > 0
            shared = z["overlap"][np.ix_(np.unique(codes[te]), np.unique(codes[tr]))]
            assert len(shared) == 1
            omitted.append((shared.size, (shared > 0).sum(), shared.max()))
            if (tr & blocked).any():
                omit[b] = True
            if clean:
                tr = tr & ~blocked
        seen[b] += 1
        a = tr[r] & ok
        prior = offset(z, tr, False)
        for key in book:
            effect = prior
            x = z["info"]
            if key != "context":
                fields = z["role"]["objective" if key == "transfer" else key]
                x = np.c_[x, fields * z["side"][:, None]]
                if key == "transfer":
                    effect = offset(z, tr, True)
            u = intercept(design(x, a))
            beta = fit(u[a], z["y"][a], 300, effect[a])
            book[key][b] = expit(effect[b] + u[b] @ beta)
    np.testing.assert_array_equal(seen, ok)
    if not clean:
        np.testing.assert_allclose(book["context"], base, atol=1e-8)
    if s == "strict":
        pairs, matched, maximum = np.asarray(omitted).T
        z["audit"] = dict(
            fold_n=len(maximum),
            overlap_folds=(maximum > 0).sum(),
            demo_pairs=pairs.sum(),
            overlap_pairs=matched.sum(),
            max_shared=maximum.max(),
        )
        print(s, "overlap clocks", omit.sum(), z["audit"], flush=True)
    return book, omit


def main():
    z = setup()
    inputs(z)
    frame = z["d"].iloc[z["r"]].reset_index(drop=True)
    result = []
    t = z["t"]
    for s in ("strict", "teams", "maps"):
        p, overlap = estimate(z, s)
        ix = np.arange(len(frame))
        scopes = {"all": ix, "first": first(z["r"], t["clock"], -ix)}
        if s == "strict":
            scopes.update(
                open=ix[z["ready"]],
                late=ix[z["late"] & z["ready"]],
                loose=ix[z["ready"] & ~z["carried"]],
                held=ix[z["carried"]],
            )
            if overlap.any():
                clean, _ = estimate(z, s, True)
                p.update({"clean_" + k: v for k, v in clean.items()})
                scopes["overlap"] = ix[overlap]
        np.savez(
            OUT / f"ulmusvalue-{s}-local.npz",
            r=z["r"],
            e=t["e"],
            ready=z["ready"],
            holdings=z["holdings"],
            overlap=overlap,
            **p,
        )
        for k, a in scopes.items():
            checks = [("context", "objective"), ("context", "transfer")]
            if k == "all":
                checks += [
                    ("context", "status"),
                    ("wrong", "objective"),
                    ("status", "objective"),
                    ("objective", "transfer"),
                ]
            if k in ("open", "overlap") and overlap.any():
                checks += [("clean_context", "clean_objective"), ("context", "clean_context")]
            evaluate(
                result,
                s,
                "injury",
                k,
                frame.iloc[a].reset_index(drop=True),
                z["y"][a],
                {b: v[a] for b, v in p.items()},
                checks,
                np.ones(len(a)),
            )
            for row in result[-len(checks) :]:
                if s == "strict":
                    row.update(overlap_n=int(overlap[a].sum()), **z["audit"])
                row["carried"] = int(z["carried"][a].sum())
                row["equipped"] = int(z["holdings"][a, 1].sum())
                row["zone"] = int(z["zone"][a].sum())
                print(
                    s,
                    k,
                    row["ref"],
                    row["model"],
                    *(round(row[m], 8) for m in ("base", "score", "gain", "low", "high")),
                    flush=True,
                )
    pd.DataFrame(result).to_csv(OUT / "ulmusvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
