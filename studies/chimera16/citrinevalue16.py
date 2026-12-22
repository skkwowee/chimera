"""Citrine. Friendly win value after a kill with no current enemy screen.

Primary on the 13,905 strict development team pauses at +32. Compare
Joint against Direct using identical team features and legal folds.
Predict each team's own win probability independently. Never pool the
two sides at inference. Include only the public clock, plant state,
kill feed, roster counts, map, friendly inventory, location and activity,
prior possible screens and estimated anonymous step and weapon reports.
A friendly observer is assumed to share team telemetry. Hearability
and vision are approximations. No opposing position, resources, health,
view or identity are exposed. The other side's eligibility is not used.

Joint prices 12 paths. The first factor has four states over +1..96
ticks: no unique first friendly with a possible enemy on screen, that
observer dies by sight +64, deals firearm damage to a newly seen opponent
after firing at or after the sample and survives, or neither. Include
deaths even without a shot. The second factor is the sign of the net
change in friendly numbers relative to rivals through +160 ticks.
Carry forward at round end. Learn a joint ridge probability forecast,
clip and normalize. Integrate logistic prices trained on observed paths
in training only. Held paths only enter evaluation. Compare ignoring
survival, ignoring numbers, ignoring both, and forcing independence
of the two predicted margins. The fitted price of a future path is an
association, never a causal effect. Screen ties count as no unique screen.

Stock is the public and friendly material baseline with public phase.
Access adds map-only directed distances to public site bounds and
friendly inventory at the original kill. Sight adds activity and
prior estimated screens. Direct adds cue and movement interactions.
Compare frozen inference with wrong listeners, reversed moving probes
and delayed cue controls. Foreground path forecast sensitivities replace
only the held path probabilities. Same .5 blend for Hybrid.

Exploratory follow-up after the primary. Ledger adds friendly freeze
purchases and previous completed round public outcomes and survivors
from this demo, resetting at each side block. Compare a simple half
logit shift based on predicted acquisition, conversion and number
changes vs the same forecasts without motion probes or reports.
Shift includes net counts and acquisition at fitted conditional prices.
No hidden opponent economics enter. Earlier results are online public
inputs only, never re-fit on held outcomes. Step and gun ablations
test how much cue channels affect the full held path model. Refit_
models retrain the path estimator with the indicated channel alone
(step or gun), wrong listener, earlier reports, or moving probes and
no reports (motion). Numbers_change tests the occurrence of a net
shift. Given_change is a diagnostic of direction conditional on an
actual nonzero change. Compute conditional probabilities for every
clock before filtering. The mix of higher pressure and lower safety
can improve occurrence without improving direction. No_direction
replaces only the sign conditional on a change with that from refit
motion, holding the likelihood of change and predicted acquisition
given signed numbers fixed. No_intensity swaps only likelihood of
change. Joint_motion substitutes the full motion-only law. Series
intervals resample held predictions only. Refits and clocks overlap.
First means earliest eligible for that side and round, not necessarily
the round's first death. Equal weight per eligible side and pause.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from camelliaview16 import first
from citrinebank16 import SPLITS, load
from gapradar16 import graph, sites
from gapsitegrid16 import routes
from history16 import OUT, development
from scipy.special import expit, logit
from sumacbuy16 import evaluate


def feed(z):
    r, clock, side = z["r"], z["tick"], z["side"]
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    ev = ev[(ev[:, 5] == 1) & (ev[:, 3] >= 0)]
    lo, hi = np.searchsorted(ev[:, 0], [r, r + 1])
    count = np.zeros((len(r), 4), int)
    balance = np.zeros(len(r), int)
    for k in range(len(r)):
        row, tick, a, j, gun, _, _ = ev[lo[k] : hi[k]].T
        dt = tick - clock[k]
        own = j // 5 == side[k]
        before = dt <= 0
        recent = (dt < -32) & (dt >= -224)
        count[k] = [5 - (before & own).sum(), 5 - (before & ~own).sum(), (recent & own).sum(), (recent & ~own).sum()]
        # Future death totals for training and scoring only.
        after = (dt > 0) & (dt <= 160)
        balance[k] = np.sign((after & ~own).sum() - (after & own).sum())
    np.testing.assert_array_equal(count[:, 0], z["size"])
    assert count[:, 1].min() >= 1
    return count, balance + 1


def ledger(d, z):
    # Current buy data are friendly only. Earlier results and deaths
    # are public, no personal opponent identifiers or items.
    idx = z["r"]
    side = z["side"]
    root = d.drop_duplicates(["series", "demo", "round"]).copy()
    firsts = root.index.to_numpy()
    inv = pd.Index(firsts).get_indexer(idx)
    assert inv.min() >= 0
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    dead = (ev[:, 5] == 1) & (ev[:, 3] >= 0)
    totals = np.zeros((len(d), 2))
    np.add.at(totals, (ev[dead, 0], ev[dead, 3] // 5), 1)
    survivors = 5 - totals[firsts]
    assert survivors.min() >= 0
    win = root.win.to_numpy(int)
    roundno = root["round"].to_numpy(int)
    block = np.where(roundno <= 24, (roundno - 1) // 12, 2 + (roundno - 25) // 3)
    demos = root.groupby(["series", "demo"]).ngroup().to_numpy()
    out = np.zeros((len(root), 2, 8))
    for k, rd in enumerate(roundno):
        past = np.flatnonzero((demos == demos[k]) & (roundno < rd) & (block == block[k]))
        if not len(past):
            continue
        past = past[np.argsort(roundno[past])]
        assert roundno[past[-1]] == rd - 1
        for s in (0, 1):
            own = win[past] == (s == 0)
            latest = own[-1]
            opp = survivors[past, 1 - s]
            out[k, s] = [
                latest,
                own.mean(),
                opp[-1],
                opp[-3:].mean(),
                latest and opp[-1] == 0,
                latest and len(past) == 1,
                latest and len(past) > 1 and not own[-2],
                len(past),
            ]
    freeze = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[idx[:, None], 0, side[:, None] * 5 + np.arange(5)]
    wealth = freeze[:, :, 2].mean(1)
    wallet = freeze[:, :, 3].mean(1)
    return np.c_[out[inv, side], wealth, wallet, wealth < 2500, (wealth < 2500) * out[inv, side, 0]]


def ingredients(d, z, counts):
    r, g, j, s, n = z["r"], z["g"], z["slot"], z["side"], z["size"]
    start = n.cumsum() - n

    def peak(v):
        return np.maximum.reduceat(v, start, axis=0)

    def mean(v):
        return np.add.reduceat(v, start, axis=0) / n.reshape((-1,) + (1,) * (v.ndim - 1))

    def bottom(v):
        return np.minimum.reduceat(v, start, axis=0)

    body = z["form_body"]
    seconds = body[start, 4] * 90
    post = z["past"][start, -1, 13] > 0
    plant_time = np.full(len(d), np.inf)
    with np.load(OUT / "fuseclock-local.npz") as f:
        plant_time[f["r"]] = f["tick"]
    np.testing.assert_array_equal(post, z["tick"] >= plant_time[r])
    age = np.maximum(0, z["tick"] - plant_time[r]) / 64
    threat = np.exp(-np.maximum(0, 115 - seconds) / 15) * (~post)
    us, them, down, up = counts.T
    net = us - them
    phase = np.where(post, age, seconds)
    pistol = np.isin(d["round"].to_numpy()[r], [1, 13])
    stock = np.c_[
        us,
        them,
        us**2,
        them**2,
        net / (us + them),
        s,
        post,
        s * post,
        phase,
        post * age,
        (1 - 2 * s) * age,
        (1 - 2 * s) * threat,
        net * post,
        net * s,
        them == 1,
        down,
        up,
        pistol,
        peak(body[:, 3]),
        mean(body[:, 5:8]),
        bottom(body[:, 5]),
        peak(body[:, 7]),
        mean(z["past"][:, -1, 6]),
    ]
    with np.load(OUT / "dahliavalue-items-local.npz") as f:
        keys = pd.MultiIndex.from_arrays(f["kills"][:, :2].T)
        valid = ~keys.duplicated(keep=False)
        idx = keys[valid].get_indexer(pd.MultiIndex.from_arrays([r, z["tick"] - 32]))
        assert idx.min() >= 0
        item = f["fields"][valid][idx[g], j]
    # Public static polygons only. No true planted location enters.
    root = Path.home() / ".awpy"
    settings = json.loads((root / "maps/map-data.json").read_text())
    distance = np.empty((len(j), 2, 2))
    for arena, b in d.iloc[r[g]].groupby("map").indices.items():
        tree, adj = graph(root / "navs" / f"de_{arena}.json")
        for k, ids in enumerate(sites(arena, tree.data, settings["de_" + arena])):
            distance[b, k] = routes(tree, adj, ids, z["past"][b][:, [0, 4], :3])[0][:, :, 0]
    near = np.exp(-distance / 750)
    best = near[:, :, 1].max(1)
    closeness = near[:, :, 1] - near[:, :, 0]
    progress = closeness[np.arange(len(j)), near[:, :, 1].argmax(1)]
    held = item[:, 0]
    kit = item[:, 3]
    toward = mean(progress)
    access = np.c_[
        stock,
        peak(item),
        peak(held * best),
        peak(held * progress),
        peak(held * body[:, 5]),
        peak(kit * best) * post,
        bottom(best),
        peak(best),
        mean(best),
        toward,
        mean(near[:, :, 1]).max(1),
        mean(near[:, :, 1]).min(1),
        (1 - 2 * s) * mean(best) * post,
        mean(best) * post,
        peak(best) * post,
        mean(best) * threat * (1 - 2 * s),
    ]
    steady = np.c_[body[:, 8:14], body[:, 26], body[:, 30:33], z["screens"].any(1), z["form_sight"][:, 33:36]]
    sight = np.c_[access, mean(steady), peak(steady[:, [3, 5, 6, 7, 10]])]

    def tactical(code):
        v = z["form_" + code]
        if code == "motion":
            cue = np.zeros((len(g), 20), "f")
            move = v[:, 48:64]
        elif code in ("prior", "wrong", "step", "gun"):
            cue = v[:, 64:84]
            move = v[:, 48:64]
        else:
            cue = v[:, 48:68]
            move = v[:, 68:84]
        if code == "full":
            np.testing.assert_array_equal(cue[:, :8], z["cue"].any(-1).reshape(len(j), 8))
        flags = cue[:, :8].reshape(len(j), 2, 4)
        heard = flags.max(2)
        known = np.c_[
            heard, flags[:, :, :2].max(2), cue[:, 8:10], cue[:, 12:16], move[:, :3].max(1), move[:, 8:11].max(1)
        ]
        return np.c_[
            sight,
            mean(known),
            peak(known[:, [0, 1, 10, 11]]),
            mean(heard * body[:, 5, None]),
            mean(heard * best[:, None]),
            mean(heard * body[:, 13, None]),
        ]

    return dict(
        stock=stock,
        access=access,
        sight=sight,
        direct=tactical("full"),
        ledger=np.c_[access, ledger(d, z)],
        motion=tactical("motion"),
        step=tactical("step"),
        gun=tactical("gun"),
        wrong=tactical("wrong"),
        prior=tactical("prior"),
        backward=tactical("backward"),
    )


def logistic(x, y):
    # All terms are standardized within the current training partition.
    w = np.zeros(x.shape[1], "f")
    reg = np.eye(len(w), dtype="f") * 130
    reg[0, 0] = 0
    for _ in range(12):
        p = expit(x @ w)
        grad = x.T @ (y - p) - reg @ w
        h = x.T @ (x * (p * (1 - p))[:, None]) + reg
        step = np.linalg.solve(h, grad)
        w += step
        if abs(step).max() < 0.00003:
            break
    assert abs(step).max() < 0.002
    return w


def scale(x, tr):
    a = x[tr]
    u = a.mean(0, dtype=float)
    v = a.std(0, dtype=float).clip(0.04)
    return lambda t: np.c_[np.ones(len(t)), ((t - u) / v).clip(-5, 5)].astype("f")


def solve(z, s, features, prism):
    y = z["win"].astype("f")
    forecast = {
        k: np.full(len(y), np.nan)
        for k in [
            "stock",
            "access",
            "ledger",
            "shift",
            "no_direction",
            "no_intensity",
            "joint_motion",
            "sight",
            "direct",
            "joint",
            "independent",
            "screen",
            "margin",
            "wrong",
            "prior",
            "backward",
            "wrong_path",
            "prior_path",
            "backward_path",
        ]
    }
    paths = {k: np.zeros_like(prism) for k in ["direct", "sight", "wrong", "prior", "backward", "step", "gun"]}
    controls = ["step", "gun", "wrong", "motion", "prior"]
    paths.update({"refit_" + k: np.zeros_like(prism) for k in controls})
    for tr, te in zip(z["train_" + s], z["test_" + s], strict=True):
        assert not np.intersect1d(z["r"][tr], z["r"][te]).size
        for k in ["stock", "access", "ledger", "sight", "direct"]:
            transform = scale(features[k], tr)
            x = transform(features[k][tr])
            test = transform(features[k][te])
            w = logistic(x, y[tr])
            forecast[k][te] = expit(test @ w)
            if k in ("sight", "direct"):
                reg = np.eye(x.shape[1], dtype="f") * 1200
                reg[0, 0] = 0
                b = np.linalg.solve(x.T @ x + reg, x.T @ prism[tr])

                def project(u, b=b):
                    q = (u @ b).clip(0.0003, 0.9997)
                    return q / q.sum(1, keepdims=True)

                paths[k][te] = project(test)
        for key in ("wrong", "prior", "backward", "step", "gun"):
            changed = transform(features[key][te])
            if key in forecast:
                forecast[key][te] = expit(changed @ w)
            paths[key][te] = project(changed)
        for ablation in controls:
            x0 = features[ablation]
            standardized = scale(x0, tr)
            w0 = standardized(x0[tr])
            b0 = np.linalg.solve(w0.T @ w0 + reg, w0.T @ prism[tr])
            paths["refit_" + ablation][te] = project(standardized(x0[te]), b0)
        for key, m in [
            ("joint", prism),
            ("screen", prism.reshape(len(y), 4, 3).sum(2)),
            ("margin", prism.reshape(len(y), 4, 3).sum(1)),
        ]:
            # Fixed factor four reduces regularization on observed branches.
            pars = logistic(np.c_[x, 4 * m[tr]], y[tr])
            p = expit((test @ pars[: x.shape[1]])[:, None] + 4 * pars[None, x.shape[1] :])
            law = paths["direct"][te].reshape(-1, 4, 3)
            if key == "joint":
                forecast[key][te] = (p * paths["direct"][te]).sum(1)
                delta = (paths["direct"][te] - paths["sight"][te]) @ (4 * pars[-12:])
                forecast["shift"][te] = expit(logit(forecast["ledger"][te]) + 0.5 * delta)
                silent = paths["refit_motion"][te].reshape(-1, 4, 3)
                q = law.sum(1)
                f = silent.sum(1)

                def numbers(activity, direction):
                    mass = activity[:, 0] + activity[:, 2]
                    loss = mass * direction[:, 0] / (direction[:, 0] + direction[:, 2])
                    return np.c_[loss, activity[:, 1], mass - loss]

                for tag, wts in [("no_direction", numbers(q, f)), ("no_intensity", numbers(f, q))]:
                    adjusted = law * (wts / q)[:, None, :]
                    np.testing.assert_allclose(adjusted.sum((1, 2)), 1, atol=2e-6)
                    forecast[tag][te] = (p * adjusted.reshape(-1, 12)).sum(1)
                forecast["joint_motion"][te] = (p * silent.reshape(-1, 12)).sum(1)
                independent = law.sum(2)[:, :, None] * law.sum(1)[:, None, :]
                forecast["independent"][te] = (p * independent.reshape(-1, 12)).sum(1)
                for code in ("wrong", "prior", "backward"):
                    forecast[code + "_path"][te] = (p * paths[code][te]).sum(1)
            else:
                forecast[key][te] = (p * law.sum(2 if key == "screen" else 1)).sum(1)
    forecast["hybrid"] = (forecast["direct"] + forecast["joint"]) / 2
    assert np.isfinite(list(forecast.values())).all()
    return forecast, paths


def report(d, z, s, p, paths, prism, counts, rows):
    frame = d.iloc[z["r"]].reset_index(drop=True)
    f = first(2 * z["r"] + z["side"], z["tick"], np.zeros(len(frame)), np.ones(len(frame), bool))
    tests = [
        ("direct", "joint"),
        ("stock", "access"),
        ("access", "sight"),
        ("sight", "direct"),
        ("access", "joint"),
        ("direct", "hybrid"),
        ("direct", "screen"),
        ("direct", "margin"),
        ("independent", "joint"),
        ("screen", "joint"),
        ("margin", "joint"),
    ]
    tests = [("access", "ledger"), ("ledger", "shift")] + tests
    tests.extend([(key, "joint") for key in ("no_direction", "no_intensity", "joint_motion")])
    for key in ("wrong", "backward", "prior"):
        tests.extend([(key, "direct"), (key + "_path", "joint")])
    scopes = dict(all=np.arange(len(frame)), first=f)
    if s == "strict":
        scopes.update(
            tied=np.flatnonzero(counts[:, 0] == counts[:, 1]),
            quiet=np.flatnonzero(z["quiet"]),
            attack=np.flatnonzero(z["side"] == 0),
            defense=np.flatnonzero(z["side"] == 1),
        )
    for name, g in scopes.items():
        b = len(rows)
        evaluate(
            rows,
            s,
            "friendly",
            name,
            frame.iloc[g].reset_index(drop=True),
            z["win"][g].astype(float),
            {k: v[g] for k, v in p.items()},
            tests if name == "all" else tests[:6],
            np.ones(len(g)),
        )
        if name == "all":
            for row in rows[b : b + 5]:
                print(
                    s,
                    row["ref"],
                    row["model"],
                    *[round(row[k], 7) for k in ["base", "score", "gain", "low", "high"]],
                    flush=True,
                )
    contrasts = [(key, "direct") for key in paths if key != "direct"]
    for label, mask in {
        "numbers_change": np.arange(12) % 3 != 1,
        "acquire": np.arange(12) // 3 > 0,
        "alive_hit": np.arange(12) // 3 == 2,
        "falls": np.arange(12) // 3 == 1,
        "numbers_gain": np.arange(12) % 3 == 2,
        "numbers_loss": np.arange(12) % 3 == 0,
    }.items():
        evals = {k: v[:, mask].sum(1).astype(float) for k, v in paths.items()}
        evaluate(
            rows,
            s,
            "friendly",
            "all",
            frame,
            prism[:, mask].sum(1).astype(float),
            evals,
            contrasts,
            np.ones(len(frame)),
            task=label,
        )
    direction = {}
    for k, q in paths.items():
        change = q.reshape(-1, 4, 3).sum(1)
        direction[k] = change[:, 2] / (change[:, 0] + change[:, 2])
    event = prism.reshape(-1, 4, 3).sum(1)
    use = event[:, 1] == 0
    evaluate(
        rows,
        s,
        "friendly",
        "changed",
        frame.loc[use].reset_index(drop=True),
        event[use, 2].astype(float),
        {k: q[use] for k, q in direction.items()},
        contrasts,
        np.ones(use.sum()),
        task="given_change",
    )
    if s == "strict":
        for h in np.argsort(-np.abs(p["direct"] - p["joint"]))[:3]:
            print(
                "case",
                z["r"][h],
                z["tick"][h],
                z["side"][h],
                frame["map"].iat[h],
                frame["round"].iat[h],
                p["direct"][h],
                p["joint"][h],
                z["win"][h],
                flush=True,
            )


def main():
    d = development()[0]
    z = load()
    counts, balance = feed(z)
    features = ingredients(d, z, counts)
    assert all(np.isfinite(v).all() for v in features.values())
    event = np.where(z["target_screen"], np.where(z["fall"] < 999, 1, np.where(z["target_survive"], 2, 3)), 0)
    prism = np.eye(12, dtype="f")[3 * event + balance]
    print("n and win by branch", prism.sum(0), prism.T @ z["win"].astype(float), flush=True)
    rows = []
    for s in SPLITS:
        p, paths = solve(z, s, features, prism)
        report(d, z, s, p, paths, prism, counts, rows)
    pd.DataFrame(rows).to_csv(OUT / "citrinevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
