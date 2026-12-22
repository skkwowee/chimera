"""Dolomite. Public kill feed and inferred equipment at friendly pauses.

Generate anonymous weapon classes from the development kill feed with
--feed, redirecting stdout to /tmp/ch16-dolomite-feed.log. No Steam IDs
or private opponent weapons enter the feed. The log contains development row,
event tick, public class only. Omit ambiguous simultaneous weapon names. With no flag read this
private log to align public kill weapon categories to Popfire. The
original kill, public feed through +32 ticks and prior rounds within
the same demo side block are eligible. Do not update after that clock.

Primary on Citrine strict development friendly pauses. Evaluate
Inferred versus Ledger on team win. Fit two ordered binary logistic
models of opponent average freeze equipment crossing 2,400 and 4,000
using only each fold's training labels. Inputs are Ledger, public kill
timing, preceding results, surviving players' publicly revealed
kill weapon classes, earlier planted rounds and friendly equipment.
For each held example, integrate conditional Ledger win logits at
the three possible buy levels using predicted probabilities only.
Opponent equipment is a label in training and an evaluation target.
It never conditions a held estimate. No held forecast enters fitting.
No hidden opponent telemetry or knowledge of their eligibility.

Direct prices exactly those same public features as a regression.
Matched conditions Direct on opponent buys and integrates as before.
Prior omits current killfeed extensions. Feed uses current killfeed
extensions but omits extra prior rounds. Earlier removes recent
(last 64 ticks) class information. Wrong cycles the players credited
with public kills within side when computing their survival.
Activity adds friendly HP, recent firing, movement and cues weighted
by friendly premium purchases, with a teammate swap check.
The visible kill weapon can be picked up, and surviving does not
imply retention. The feed ends at round end and misses later losses.
No actual player communication, screen perception or intent inferred.

Team pauses get equal weight with earlier rounds used as public
online inputs only. First scores the first eligible pause per side
and round. Additional refits overlap. Series intervals condition on
predictions and exploratory design choices. After seeing stronger
gains on first pauses, separate later, 5v4, non-pistol, and first
pauses revealing at least one enemy kill weapon vs none. Gate
updates only at the first eligible side pause, detected from past
and present eligibility. Compare on all pauses as a sensitivity.
Low and high equipment metrics are binary Brier using mean equipment
per opponent below 2,400 and at least 4,000, respectively. Class 1
is pistols, class 3 AK, M4, AUG or SG 553, class 4 AWP or automatic
sniper. Class 2 covers other guns. Class 0 includes omitted ties.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from citrinevalue16 import SPLITS, evaluate, feed, first, ingredients, load, logistic, scale
from fireclock16 import GUNS, DemoParser, sources
from history16 import OUT, development
from scipy.special import expit

FEED = Path("/tmp/ch16-dolomite-feed.log")


def emit(d):
    demos = d.groupby(d.series.astype(str) + "/" + d.demo).indices
    done = set()
    for p, k in sources():
        if k not in demos or k in done:
            continue
        demo = DemoParser(str(p))
        deaths = demo.parse_event("player_death")
        gun = deaths.weapon.str.removeprefix("weapon_")
        level = gun.isin(GUNS).to_numpy().astype(int) * 2
        level[
            gun.isin(
                [
                    "deagle",
                    "glock",
                    "cz75a",
                    "p250",
                    "elite",
                    "revolver",
                    "fiveseven",
                    "usp_silencer",
                    "tec9",
                    "hkp2000",
                ]
            )
        ] = 1
        level[gun.isin(["ak47", "m4a1", "m4a1_silencer", "aug", "sg556"])] = 3
        level[gun.isin(["awp", "scar20", "g3sg1"])] = 4
        with np.load(OUT / "smokecenters_local" / (k.replace("/", "_") + ".npz")) as f:
            bounds = f["rounds"]
        ticks = deaths.tick.to_numpy(int)
        for rd, x in d.iloc[demos[k]].groupby("round"):
            a, b = bounds[rd - 1]
            for q in np.flatnonzero((ticks >= a) & (ticks <= b)):
                print(x.index.min(), ticks[q], level[q])
        done.add(k)
        sys.stdout.flush()
        if len(done) % 10 == 0:
            print("parsed", len(done), file=sys.stderr, flush=True)
    assert done == set(demos)


def align():
    rows = np.loadtxt(FEED, dtype=int)
    ev = np.load(OUT / "popfire-local.npz")["events"]
    ev = ev[ev[:, 5] == 1]
    rows = rows[np.lexsort((rows[:, 1], rows[:, 0]))]
    np.testing.assert_array_equal(rows[:, :2], ev[:, :2])
    unique = ~pd.MultiIndex.from_arrays(rows[:, :2].T).duplicated(keep=False)
    level = rows[:, 2] * unique
    np.testing.assert_array_equal(level[unique] > 0, ev[unique, 4] == 1)
    print("events, unique, labels", len(ev), unique.sum(), np.bincount(level), flush=True)
    return ev, level


def announced(z, ev, level):
    lo, hi = np.searchsorted(ev[:, 0], [z["r"], z["r"] + 1])
    card = np.zeros((len(lo), 3, 14))
    for k, (u, v) in enumerate(zip(lo, hi, strict=True)):
        s = z["side"][k]
        now = z["tick"][k]
        _, tick, a, b, _, _, _ = ev[u:v].T
        active = tick <= now
        dead = b[active & (b >= 0)]
        alive = np.ones(10, bool)
        alive[dead] = False
        assert alive[s * 5 : s * 5 + 5].sum() == z["size"][k]
        valid = active & (a >= 0) & (b >= 0) & (a // 5 != b // 5)
        a = a[valid]
        old = now - tick[valid]
        cls = level[u:v][valid]
        foe = a // 5 != s
        recent = old <= 64
        for i in range(3):
            gun = np.where(recent, 0, cls) if i == 1 else cls
            slot = (a + 1) % 5 + a // 5 * 5 if i == 2 else a
            live = alive[slot]
            armed = gun >= 3
            small = gun == 1
            exposed = foe & live
            card[k, i] = [
                (foe & small).sum(),
                (foe & armed).sum(),
                (foe & (gun == 4)).sum(),
                (foe & (gun == 2)).sum(),
                (exposed & armed).sum(),
                (exposed & small).sum(),
                (exposed & (gun == 4)).sum(),
                (~foe & small).sum(),
                (~foe & armed).sum(),
                (~foe & live & armed).sum(),
                np.unique(a[foe]).size,
                np.unique(a[~foe]).size,
                (foe & recent).sum(),
                (~foe & recent).sum(),
            ]
    return card


def past(d, z, ev, level):
    # No transfer over a side-block boundary or across demos.
    root = d.drop_duplicates(["series", "demo", "round"])
    start = root.index.to_numpy()
    rr = root["round"].to_numpy()
    group = root.groupby(["series", "demo"]).ngroup().to_numpy()
    block = np.where(rr <= 24, (rr - 1) // 12, 2 + (rr - 25) // 3)
    wins = root.win.to_numpy()
    planted = np.zeros(len(d))
    with np.load(OUT / "fuseclock-local.npz") as f:
        planted[f["r"]] = 1
    pos = pd.Index(start).get_indexer(z["r"])
    assert pos.min() >= 0
    counts = np.zeros((len(root), 2, 5))
    lo, hi = np.searchsorted(ev[:, 0], [start, start + 1])
    for k, (u, v) in enumerate(zip(lo, hi, strict=True)):
        a, b = ev[u:v, 2:4].T
        public = level[u:v]
        alive = np.ones(10, bool)
        alive[b[b >= 0]] = False
        for s in (0, 1):
            valid = (a >= 0) & (b >= 0) & (a // 5 == s) & (a // 5 != b // 5)
            elite = valid & (public >= 3)
            counts[k, s] = [
                alive[s * 5 : s * 5 + 5].sum(),
                elite.sum(),
                (elite & alive[a]).sum(),
                (valid & (public == 1)).sum(),
                valid.sum(),
            ]
    out = np.zeros((len(root), 2, 14))
    for k, number in enumerate(rr):
        history = np.flatnonzero((group == group[k]) & (block == block[k]) & (rr < number))
        if not len(history):
            continue
        h = history[np.argsort(rr[history])]
        assert rr[h[-1]] == number - 1 and (start[h] < start[k]).all()
        for s in (0, 1):
            enemy = counts[h, 1 - s]
            own = counts[h, s]
            loss = wins[h] == (1 - s == 0)
            z0 = planted[start[h[-1]]]
            streak = np.cumprod(~loss[::-1]).sum()
            out[k, s] = np.r_[
                enemy[-1, 1:],
                enemy[-3:, 1:].mean(0),
                own[-1, [0, 2]],
                z0,
                z0 * (s == 1),
                min(streak, 4),
                loss[-3:].sum(),
            ]
    return out[pos, z["side"]]


def purchases(z):
    f = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")
    r, g, j = z["r"], z["g"], z["slot"]
    own = f[r[g], 0, j]
    premium = (own[:, 12:16].sum(1) > 0).astype(float)
    body = z["form_body"]
    n = z["size"]

    def activity(w):
        actions = np.c_[body[:, 5], body[:, 6], body[:, 13], body[:, 30], z["cue"].any((2, 3))]
        return np.add.reduceat(actions * (w - np.bincount(g, w)[g] / n[g])[:, None], n.cumsum() - n, axis=0)

    start = n.cumsum() - n
    surviving = np.add.reduceat(np.c_[premium, own[:, 12], own[:, 4]], start, axis=0)
    return np.c_[surviving, activity(premium)], np.c_[surviving, activity(premium[z["peer"]])]


def target(z):
    # Opposing resources are training targets and evaluation labels only.
    f = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")
    gear = f[z["r"][:, None], 0, (1 - z["side"][:, None]) * 5 + np.arange(5), 2].mean(1)
    return np.eye(3, dtype="f")[np.searchsorted([2400, 4000], gear, side="right")]


def fits(z, s, ledger, history, cards, actors, labels):
    y = z["win"].astype("f")
    p = {
        k: np.full(len(y), np.nan)
        for k in (
            "ledger",
            "direct",
            "matched",
            "activity",
            "actor_swap",
            "inferred",
            "prior",
            "feed",
            "earlier",
            "wrong",
            "basic",
        )
    }
    dist = {k: np.zeros_like(labels) for k in ("inferred", "prior", "feed", "earlier", "wrong", "basic")}
    inputs = dict(
        basic=ledger,
        prior=np.c_[ledger, history],
        feed=np.c_[ledger, cards[:, 0]],
        inferred=np.c_[ledger, history, cards[:, 0]],
    )
    alt = dict(earlier=np.c_[ledger, history, cards[:, 1]], wrong=np.c_[ledger, history, cards[:, 2]])
    for tr, te in zip(z["train_" + s], z["test_" + s], strict=True):
        assert not np.intersect1d(z["r"][tr], z["r"][te]).size
        q = labels[tr]

        def prices(a, b, q=q, tr=tr):
            w = logistic(np.c_[a, q * 4], y[tr])
            return expit((b @ w[:-3])[:, None] + 4 * w[None, -3:])

        for name, x in inputs.items():
            transform = scale(x, tr)
            a = transform(x[tr])
            b = transform(x[te])
            if name == "basic":
                p["ledger"][te] = expit(b @ logistic(a, y[tr]))
                fixed = prices(a, b)
            model = np.stack([logistic(a, 1 - q[:, 0]), logistic(a, q[:, 2])], axis=1)

            def buy(v, model=model):
                hi, lo = np.sort(expit(v @ model), axis=1)[:, ::-1].T
                return np.c_[1 - hi, hi - lo, lo]

            dist[name][te] = buy(b)
        for name, x in alt.items():
            dist[name][te] = buy(transform(x[te]))
        for k, v in dist.items():
            p[k][te] = (v[te] * fixed).sum(1)
        p["direct"][te] = expit(b @ logistic(a, y[tr]))
        p["matched"][te] = (prices(a, b) * dist["inferred"][te]).sum(1)
        action, control = actors
        reshape = scale(action, tr)
        w = logistic(np.c_[a, reshape(action[tr])[:, 1:]], y[tr])
        for name, v in [("activity", action), ("actor_swap", control)]:
            p[name][te] = expit(np.c_[b, reshape(v[te])[:, 1:]] @ w)
    p["blend"] = (p["matched"] + p["inferred"]) / 2
    assert np.isfinite(list(p.values())).all()
    for d in dist.values():
        np.testing.assert_allclose(d.sum(1), 1, atol=1e-6)
    return p, dist


def score(d, z, s, p, law, labels, counts, cards, rows):
    r = z["r"]
    frame = d.iloc[r].reset_index(drop=True)
    y = z["win"].astype(float)
    tests = [
        ("ledger", "inferred"),
        ("ledger", "direct"),
        ("ledger", "matched"),
        ("ledger", "activity"),
        ("direct", "activity"),
        ("actor_swap", "activity"),
        ("direct", "matched"),
        ("ledger", "blend"),
    ] + [(k, "inferred") for k in ("basic", "prior", "feed", "earlier", "wrong", "direct")]
    firsts = first(2 * r + z["side"], z["tick"], np.zeros(len(y)), np.ones(len(y), bool))
    first_mask = np.zeros(len(y), bool)
    first_mask[firsts] = True
    p["gate"] = np.where(first_mask, p["inferred"], p["ledger"])
    tests.extend([("ledger", "gate"), ("inferred", "gate")])
    scopes = dict(all=np.arange(len(y)), first=firsts, later=np.flatnonzero(~first_mask))
    if s == "strict":
        public = cards[:, 0, :4].sum(1) > 0
        scopes.update(
            first_revealed=np.flatnonzero(public & first_mask),
            first_absent=np.flatnonzero(~public & first_mask),
            opening=np.flatnonzero(counts[:, :2].sum(1) == 9),
            nonpistol=np.flatnonzero(~np.isin(frame["round"], [1, 13])),
            revealed=np.flatnonzero(public),
            absent=np.flatnonzero(~public),
            even=np.flatnonzero(counts[:, 0] == counts[:, 1]),
            ct=np.flatnonzero(z["side"] == 1),
            t=np.flatnonzero(z["side"] == 0),
        )
    for key, i in scopes.items():
        b = len(rows)
        evaluate(
            rows,
            s,
            "friendly",
            key,
            frame.iloc[i].reset_index(drop=True),
            y[i],
            {k: v[i] for k, v in p.items()},
            tests if key == "all" else tests[:-2] if key.startswith("first") else tests[:4],
            np.ones(len(i)),
        )
        if key == "all":
            for row in rows[b : b + 5]:
                print(
                    s,
                    key,
                    row["ref"],
                    row["model"],
                    *[round(row[k], 7) for k in ["base", "score", "gain", "low", "high"]],
                    flush=True,
                )
    for col, task in [(0, "low"), (2, "high")]:
        estimates = {k: v[:, col].astype(float) for k, v in law.items()}
        evaluate(
            rows,
            s,
            "friendly",
            "all",
            frame,
            labels[:, col].astype(float),
            estimates,
            [(k, "inferred") for k in law if k != "inferred"],
            np.ones(len(y)),
            task=task,
        )
    if s == "strict":
        order = np.argsort(-abs(p["inferred"] - p["prior"]))
        right = (p["inferred"] - p["prior"]) * (2 * y - 1) > 0
        for h in np.r_[order[right[order]][:2], order[~right[order]][:2]]:
            print(
                "case",
                r[h],
                z["tick"][h],
                z["side"][h],
                frame["map"].iat[h],
                frame["round"].iat[h],
                cards[h, 0, :4],
                law["inferred"][h],
                p["ledger"][h],
                p["inferred"][h],
                y[h],
                flush=True,
            )


def main():
    d = development()[0]
    if "--feed" in sys.argv:
        emit(d)
        return
    z = load()
    ev, level = align()
    counts, _ = feed(z)
    features = ingredients(d, z, counts)
    cards = announced(z, ev, level)
    history = past(d, z, ev, level)
    actors = purchases(z)
    labels = target(z)
    rows = []
    for s in SPLITS:
        p, dist = fits(z, s, features["ledger"], history, cards, actors, labels)
        score(d, z, s, p, dist, labels, counts, cards, rows)
    pd.DataFrame(rows).to_csv(OUT / "dolomitevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
