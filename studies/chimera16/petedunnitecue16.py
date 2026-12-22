"""Petedunnite. A second kill or a death after the first post-kill miss?

Spectator development only. Use Esseneite's first eligible missed firearm
report for a living shooter 1..16 ticks after their latest opposing kill.
One clock per shooter, round and prior kill tick. No future retry needed.
Keep short rounds. Observe through the end of the miss, forecast the next
64 ticks or round end. Give and Take mean dealing or taking opposing gun
damage, Kill any new opposing kill, Death any death. Preserve the four
joint outcomes including both, even if a kill occurs after death. Neither
the original kill nor a miss identifies a player's current intention.

Resources includes refreshed death masks, pose health and equipment,
elapsed time and a flag for an obsolete nearest-by-view rival. Threat
adds incoming angles, distance, reported burst and pose state. Angle also
uses the shooter's view. Stale retains angles to pose-live opponents.
Combat adds Kosmochlor prior firing and damage reports. Move adds
Esseneite-pose body offsets with Omphacite +6 stride projections. Static
retains current offsets and speed. Reverse mirrors the displacement at
scoring. Old and Peer replace the shooter's heading at the same location
using an older pose or the nearest available living teammate. These fixed
Angle probes use the original heading when unavailable. Independent
maxima of incoming and outgoing alignment may refer to different rivals.
No inferred perception or causal claims.

Fit separate binary logits, then a joint model where death probability
can depend on a second kill. Only training observes the flag. Integrate
all four branches at scoring. Independent combines the marginal fits
without this dependence. Joint loss sums four squared errors. Survive
means kill without death. Round pricing conditions a resources model on
both flags in training and integrates over the forecast branches. Direct
uses the same predictor inputs as the corresponding tactical model.
Oracle reads both future labels as a hindsight diagnostic.

Strict excludes both teams, event and map. Teams allows the same map.
Maps omits only the map. First is earliest qualified miss per round.
Exposed requires incoming alignment within 8 log(2) degrees and Aligned
requires outgoing alignment within 5 log(2) degrees without an obsolete
rival. Early means a miss within eight ticks of the original kill.
Series intervals use 10,000 fixed-forecast bootstrap draws, unadjusted.
Loss differences favor the second model when positive. Calibration and
first crossings show predicted and observed rates. Use highest score on
the first crossing tick per round. Lead to a successful kill-only alert
is to the kill, with survival checked through closure. All lead times in
seconds at 64 Hz. Thresholds and examples are exploratory.
"""

import esseneitecue16 as e
import numpy as np
import pandas as pd
from esseneitecue16 import development, g, k, m


def forward(clock, at, key):
    arr = clock[key]
    i = np.searchsorted(arr, at, side="right")
    return np.where(i < len(arr), arr[i.clip(max=len(arr) - 1)] - at, 999).clip(1, 999)


def movement(idx, r, t, u):
    r0, t0, u0, x, age, gap, alive, _, _ = e.readings()
    for expected, v in zip((r, t, u), (r0, t0, u0), strict=True):
        np.testing.assert_array_equal(expected, v[idx])
    x, age, gap, alive = (v[idx] for v in (x, age, gap, alive))
    key = k.events()["dead"]
    probe = (r[:, None] * 100 + np.arange(10)[None, :]) * 10**7 + t[:, None]
    i = np.searchsorted(key, probe, side="right") - 1
    gone = (i >= 0) & (probe - key[np.maximum(i, 0)] <= age[:, None])
    x[:, :, 5] = np.where(gone, 0, x[:, :, 5])
    return m.views(r, t, x, age, u, gap, alive & ~gone)


def sample(d):
    b = e.build(d)
    clock = k.events()
    t, r, u = b["t"], b["r"], b["actor"]
    a = b["ages"][:, 2]
    eligible = np.flatnonzero(b["kill"] & ~b["stop"])
    key = (r * 100 + u) * 10**7 + t - a
    ordered = eligible[np.argsort(t[eligible], kind="stable")]
    idx = ordered[np.unique(key[ordered], return_index=True)[1]]
    assert np.isin(key[idx], clock["kill"]).all()
    assert ((a[idx] >= 1) & (a[idx] <= 16)).all()
    r, t, u, a = (v[idx] for v in (r, t, u, a))
    frame = d.iloc[r].reset_index(drop=True)
    at = (100 * r + u) * 10**7 + t
    give, take, kill, dead = (forward(clock, at, name) for name in ("give", "take", "kill", "dead"))
    y = np.c_[give <= 64, take <= 64, kill <= 64, dead <= 64, b["win"][idx]] * 1.0
    core = np.c_[b["resources"][idx], a / 16, b["dead"][idx]]
    fresh = b["arms"]["pivot"][idx, :19]
    stale = b["arms"]["pair"][idx, :19]
    history = b["arms"]["pivot"][idx, 19:43]
    incoming = [1, 3, 8, 9, 11, 13, 14, 15, 16, 17, 18]
    view = movement(idx, r, t, u)
    np.testing.assert_allclose(fresh, view["simple"])
    combat = np.c_[core, fresh, history]
    forms = dict(
        resources=core,
        threat=np.c_[core, fresh[:, incoming]],
        angle=np.c_[core, fresh],
        stale=np.c_[core, stale],
        combat=combat,
        move=np.c_[combat, view["move"][:, 19:]],
        static=np.c_[combat, view["static"][:, 19:]],
    )
    probes = dict(
        old=np.c_[core, view["old"]], peer=np.c_[core, view["peer"]], reverse=np.c_[combat, view["reverse"][:, 19:]]
    )
    joint = (y[:, 2] + 2 * y[:, 3]).astype(int)
    print(
        "clocks",
        len(r),
        "rounds",
        len(np.unique(r)),
        "series",
        frame.series.nunique(),
        "events",
        y.sum(0),
        "joint",
        np.bincount(joint, minlength=4),
        "both posthumous and tied",
        np.sum((joint == 3) & (kill > dead)),
        np.sum((joint == 3) & (kill == dead)),
        "stale",
        b["dead"][idx].sum(),
        "empty mask",
        b["lost"][idx].sum(),
        flush=True,
    )
    return dict(
        r=r,
        t=t,
        actor=u,
        age=a,
        frame=frame,
        y=y,
        events=np.c_[give, take, kill, dead],
        joint=joint,
        classes=np.eye(4)[joint],
        forms=forms,
        probes=probes,
        obsolete=b["dead"][idx],
        none=b["lost"][idx],
        aim=fresh[:, 0] > 0.5,
        threat=fresh[:, 3] > 0.5,
    )


def joint(kill, d0, d1):
    return np.c_[(1 - kill) * (1 - d0), kill * (1 - d1), (1 - kill) * d0, kill * d1]


def fit(b, cv, wide):
    y = b["y"]
    flags = y[:, 2:4] * 4
    core = b["forms"]["resources"]
    bank = {}

    def assign(key, index, values):
        if key not in bank:
            bank[key] = np.full((len(y), values.shape[1]), np.nan)
        bank[key][index] = values

    for tr, te in zip(*cv, strict=True):
        base, st = m.transform(core, tr)
        coef = m.logistic(np.c_[base, flags[tr]], y[tr, -1], penalty=120)
        score = st(core[te]) @ coef[:-2]
        prices = m.expit(score[:, None] + 4 * np.array([0.0, coef[-2], coef[-1], coef[-2:].sum()]))
        oracle = m.expit(score + flags[te] @ coef[-2:])
        for tag, raw in b["forms"].items():
            if not wide and tag == "static":
                continue
            x, std = m.transform(raw, tr)
            weights = np.column_stack([m.logistic(x, v, penalty=120) for v in y[tr].T])
            cond = m.logistic(np.c_[x, flags[tr, 0]], y[tr, 3], penalty=120)
            variants = {tag: raw}
            if wide and tag == "angle":
                variants.update(old=b["probes"]["old"], peer=b["probes"]["peer"])
            if wide and tag == "move":
                variants["reverse"] = b["probes"]["reverse"]
            for key, test in variants.items():
                xx = std(test[te])
                p = m.expit(xx @ weights)
                d = xx @ cond[:-1]
                probs = joint(p[:, 2], m.expit(d), m.expit(d + 4 * cond[-1]))
                assign(key, te, np.c_[p, probs, (prices * probs).sum(1), oracle])
                if key == "combat":
                    free = joint(p[:, 2], p[:, 3], p[:, 3])
                    assign("independent", te, np.c_[p, free, (prices * free).sum(1), oracle])
    for v in bank.values():
        assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1
        assert np.allclose(v[:, 5:9].sum(1), 1) and np.allclose(v[:, 6] + v[:, 8], v[:, 2])
    return bank


def score(rows, b, split, scope, idx, arms, loss, keys, panel):
    for one, two in arms:
        if one not in loss or two not in loss:
            continue
        g.summarize(
            rows, b["frame"].iloc[idx], panel, split, scope, one + "_vs_" + two, keys, loss[one][idx], loss[two][idx]
        )


def alarms(rows, b, bank):
    y = b["y"]
    for name in ("resources", "threat", "angle", "combat", "move"):
        v = bank[name]
        for label, p, truth, cut, col in (
            ("death", v[:, 7] + v[:, 8], y[:, 3] > 0.5, 0.30, 3),
            ("survive", v[:, 6], b["joint"] == 1, 0.15, 2),
        ):
            idx = e.first_crossing(b, p, cut)
            if not len(idx):
                continue
            ok = truth[idx]
            rows.append(
                dict(
                    panel="alarm",
                    split="strict",
                    scope="round",
                    design=name,
                    endpoint=label,
                    n=len(idx),
                    one=p[idx].mean(),
                    two=ok.mean(),
                    threshold=cut,
                    hits=ok.sum(),
                    rounds=len(np.unique(b["r"])),
                    median_s=np.median(b["events"][idx[ok], col]) / 64 if ok.any() else np.nan,
                )
            )
            if name != "combat":
                continue
            for how, choose in (("correct", ok), ("false", ~ok), ("both", b["joint"][idx] == 3)):
                if not choose.any():
                    continue
                a = idx[choose]
                k0 = a[np.argmax(p[a])]
                f = b["frame"].iloc[k0]
                print(
                    "example",
                    label,
                    how,
                    f.series,
                    f.demo,
                    f["round"],
                    b["t"][k0],
                    g.slot(b["actor"][k0]),
                    "age",
                    b["age"][k0],
                    "prob",
                    round(float(p[k0]), 5),
                    "event lags",
                    b["events"][k0],
                    "win",
                    bool(y[k0, 4]),
                    flush=True,
                )


def report(rows, b, split, bank):
    y = b["y"]
    state = b["classes"]
    keys = ["joint", "give", "take", "kill", "death", "survive", "both"]

    def tactical(v):
        sq = (v[:, 5:9] - state) ** 2
        # Marginal Death here uses the same joint forecast as the alerts.
        return np.c_[sq.sum(1), (v[:, :3] - y[:, :3]) ** 2, (v[:, 7] + v[:, 8] - y[:, 3]) ** 2, sq[:, 1], sq[:, 3]]

    loss = {name: tactical(v) for name, v in bank.items()}
    wins = {
        a + "_" + k0: ((v[:, j] - y[:, 4]) ** 2)[:, None]
        for a, v in bank.items()
        for k0, j in (("direct", 4), ("price", 9))
    }
    wins["oracle"] = ((bank["combat"][:, 10] - y[:, 4]) ** 2)[:, None]
    ids = np.arange(len(y))
    scopes = dict(all=ids, first=e.first(b, ids))
    if split == "strict":
        scopes.update(
            stale=np.flatnonzero(b["obsolete"]),
            live=np.flatnonzero(~b["obsolete"]),
            exposed=np.flatnonzero(b["threat"]),
            aligned=np.flatnonzero(b["aim"] & ~b["obsolete"]),
            early=np.flatnonzero(b["age"] <= 8),
            late=np.flatnonzero(b["age"] > 8),
        )
    for scope, idx in scopes.items():
        arms = [
            ("resources", "combat"),
            ("threat", "angle"),
            ("stale", "angle"),
            ("angle", "combat"),
            ("independent", "combat"),
            ("combat", "move"),
        ]
        if scope in ("all", "first"):
            arms += [
                ("resources", "angle"),
                ("old", "angle"),
                ("peer", "angle"),
                ("reverse", "move"),
                ("static", "move"),
            ]
            score(rows, b, split, scope, idx, arms, loss, keys, "tactical")
        else:
            score(rows, b, split, scope, idx, arms, {k0: v[:, :1] for k0, v in loss.items()}, ["joint"], "tactical")
        compare = [
            ("resources_direct", "combat_price"),
            ("threat_direct", "combat_price"),
            ("combat_direct", "combat_price"),
        ]
        if scope in ("all", "first"):
            compare += [
                ("resources_price", "combat_price"),
                ("threat_price", "combat_price"),
                ("angle_price", "combat_price"),
                ("combat_price", "move_price"),
                ("resources_direct", "combat_direct"),
                ("resources_direct", "threat_direct"),
                ("independent_price", "combat_price"),
                ("oracle", "combat_price"),
            ]
        score(rows, b, split, scope, idx, compare, wins, ["actor_side"], "win")
        if split == "strict":
            flag = state[idx]
            rows.append(
                dict(
                    panel="state",
                    split=split,
                    scope=scope,
                    design="observed",
                    endpoint="joint",
                    n=len(idx),
                    neither=flag[:, 0].sum(),
                    survive=flag[:, 1].sum(),
                    death_only=flag[:, 2].sum(),
                    both=flag[:, 3].sum(),
                    give=y[idx, 0].sum(),
                    take=y[idx, 1].sum(),
                    wins=y[idx, 4].sum(),
                )
            )
    if split != "strict":
        return
    for name in ("resources", "threat", "angle", "combat", "independent", "move"):
        v = bank[name]
        g.summarize(
            rows,
            b["frame"],
            "calibration",
            split,
            "all",
            name,
            ["give", "take", "kill", "death", "survive", "both", "round"],
            np.c_[v[:, :3], v[:, 7] + v[:, 8], v[:, 6], v[:, 8], v[:, 9]],
            np.c_[y[:, :4], state[:, 1], state[:, 3], y[:, 4]],
        )
    alarms(rows, b, bank)


def main():
    d = development()[0]
    b = sample(d)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
        bank = fit(b, cv, split == "strict")
        report(rows, b, split, bank)
        print("done", split, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "petedunnitecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
