"""Zirconolite. Can an anonymous gun sector price the next casualty?

Strict impact primary is friendly round win Brier with Shared versus
Tourmalinite Reach_path. Mechanism checks are whether the victim and
the unnamed original shooter die by two seconds. Use inferred enemy
buy and two-second casualty scenarios from Onyx. Add directional cues
to the victim death hazard, and to shooter death conditional on victim
outcome. At inference enumerate both rival buys and possible deaths.
Apply one joint Newton update per enlarged logistic regression at the
training-only optimum of the original model. Keep the original
helper, secondary casualty and conversion regressions fixed. No held
labels, actual attacker identity or exact source geometry in pricing.

Simulate relative gun sectors in eight ticks ending at the first hurt.
Interpolate between stored poses no later than impact. Quantize to 30
degrees relative to listener yaw at impact. A friendly shot within
2000 units masks the whole bin for the listener. Otherwise report
occupied sectors for any firearm within 2000. No shooter identity, exact
range or number of colocated shooters. This is a cooperative spectator
proxy without attenuation, walls or verification of actual hearing.
Test whether the recipient was caught looking away, whether teammates
faced those sectors and whether their aim moves toward them. Later
landmarks use the same impact reports with refreshed friendly poses.
Count omits bearing. Personal uses only the victim's sectors. Earlier
uses the prior eight ticks. Spin rotates reports independently across
listener rows. Swap rotates only helpers' report assignments. Frozen
keeps impact aim at later decisions. No future poses in features.

Development only. Same survivor requirement, economic inputs,
friendly site features, roster and public history as Tourmalinite.
Strict excludes both teams, event and map. Teams permits shared maps.
Maps permits overlapping series. Map_series removes these. First
means first eligible wound per round and side. Fresh_round evaluates
rounds not seen at +32 only after scoring. Ages overlap. Whole-series
intervals condition on predictions. No adjustment for prior studies.
"""

import numpy as np
import pandas as pd
from feldsparcue16 import TIMES
from ilmenitevalue16 import (
    OUT,
    POSSIBLE,
    SHORT,
    THEM,
    US,
    VALUE,
    build,
    dataset,
    expand,
    first,
    hazard,
    intervals,
    logistic,
    rest,
)
from ilmenitevalue16 import scale as standard
from onyxvalue16 import arrays, episode
from peridotvalue16 import paths, recurse
from scipy.special import expit
from tourmalinitevalue16 import access


def reports(data, t):
    _, c, poses, raw = data
    ix = np.arange(len(t["r"]))
    g = t["g"]
    owner = t["v"]
    slot = np.zeros((len(ix), 5), int)
    slot[:, 0] = owner
    slot[g, np.arange(len(g)) - t["begin"][g] + 1] = t["person"]
    live = np.arange(5) <= t["size"][:, None]
    assert ((slot // 5 == t["side"][:, None]) | ~live).all()
    query = lambda z: pd.MultiIndex.from_arrays([z[k] for k in ["r", "tick"]] + [z["v"] if "v" in z else z["j"]])
    h = query(c).get_indexer(query(t))
    assert h.min() >= 0
    fire = raw[(raw[:, 4] == 1) & (raw[:, 5] == 2) & (raw[:, 2] >= 0)]
    start, stop = np.searchsorted(fire[:, 0], [t["r"], t["r"] + 1])
    n = stop - start
    i = np.repeat(ix, n)
    k = np.arange(len(i)) + (start - n.cumsum() + n)[i]
    lag = t["tick"][i] - fire[k, 1]
    use = (lag >= 0) & (lag < 16)
    i, lag, src = i[use], lag[use], fire[k[use], 2]

    # World coordinates are local to the simulator. Return sectors only.
    def pos(w):
        a = poses[h[i], 1, w, :3]
        b = poses[h[i], 2, w, :3]
        return b + (a - b) * lag[:, None] / 16

    sector = np.zeros((len(ix), 2, 5, 12), bool)
    yaw = poses[h[:, None], 2, slot, 3]
    for j in range(5):
        w = slot[i, j]
        toward = pos(src) - pos(w)
        inrange = live[i, j] & (src != w) & (np.linalg.norm(toward, axis=1) <= 2000)
        same = src // 5 == w // 5
        m = i * 2 + lag // 8
        masked = np.bincount(m[inrange & same], minlength=2 * len(ix)) > 0
        take = inrange & ~masked[m]
        angle = np.rad2deg(np.arctan2(toward[:, 1], toward[:, 0]))
        bucket = ((angle - yaw[i, j] + 15) // 30).astype(int) % 12
        sector[i[take], lag[take] // 8, j, bucket[take]] = True
    assert not sector.transpose(0, 2, 1, 3)[~live].any()
    return sector


def cues(data, t, age):
    sector = reports(data, t)
    g = t["g"]
    pose = t["injured"]
    mates = t["track"]
    step = np.searchsorted(TIMES, age)
    assert pose.shape[1] == step + 1
    close = np.exp(-np.linalg.norm(pose[g, 2, :3] - mates[:, 2, :3], axis=1) / 700)
    rank = np.arange(len(g)) - t["begin"][g] + 1

    def features(when=0, spin=False, swap=False, frozen=False):
        f = sector[:, when]
        if spin:
            rng = np.random.default_rng(1601)
            f = np.take_along_axis(f, (np.arange(12) + rng.integers(0, 12, size=(*f.shape[:2], 1))) % 12, axis=2)
        p = f[:, 0]
        q = f[g, rank]
        if swap:
            q = q[t["wrong"]]

        def ang(bins, x):
            delta = 0 if frozen else (x[:, -1, 3] - x[:, 2, 3])[:, None]
            angle = np.arange(12) * 30
            dot = np.cos(np.deg2rad(angle - delta))
            now = np.sum(dot * bins, axis=1) / bins.sum(1).clip(1)
            aligned = (np.exp((dot - 1) * 5) * bins).max(1)
            return now, aligned

        u, v = ang(p, pose)
        a, b = ang(q, mates)

        def pool(z):
            return np.add.reduceat(z, t["begin"])

        n = p.sum(1)
        count = np.c_[n > 0, n > 1, pool(q.any(1)), pool(close * q.any(1))]
        personal = np.c_[count, u, v, u * (pose[:, 2, 5] < 45)]
        shared = np.c_[personal, pool(a), pool(b * close), np.maximum.reduceat(b, t["begin"]), u * pool(b * close)]
        return count, personal, shared

    count, personal, shared = features()
    return dict(
        count=count,
        personal=personal,
        shared=shared,
        spin=features(spin=True)[2],
        earlier=features(when=1)[2],
        swap=features(swap=True)[2],
        frozen=features(frozen=True)[2],
    )


def corrected(train, test, labels, cond, buy, variants):
    # Training Hessian with the same intercept exemption and ridge
    # as citrinevalue16.logistic. Solve the new block by Schur complement.
    x = np.c_[train, 4 * buy, 3 * cond].astype("f")
    w = logistic(x, labels)

    def forecast(a):
        eta = (test @ a[:-4])[:, None] + 4 * a[None, -4:-1]
        return np.stack([eta, eta + 3 * a[-1]], axis=2)

    base = forecast(w)
    result = {"base": expit(base)}
    p = expit(x @ w)
    wt = (p * (1 - p))[:, None]
    h = x.T @ (wt * x) + 130 * np.eye(len(w))
    h[0, 0] -= 130
    proj = np.linalg.solve(h, x.T * wt.T)
    for name, (l, r) in variants.items():
        delta = proj @ l
        resid = l - x @ delta
        beta = np.linalg.solve(l.T @ (wt * resid) + 130 * np.eye(l.shape[1]), l.T @ (labels - p))
        result[name] = expit(base + (r @ beta)[:, None, None] - forecast(delta @ beta))
    return result


def project(z, tr, te, seq, extra, report):
    x, public, moves, buy, fate, initial, code, end, y = z
    mat = standard(x, tr)
    lhs, rhs = mat(x[tr]), mat(x[te])
    mot = standard(moves, tr)
    a = np.c_[lhs, mot(moves[tr])[:, 1:]]
    v = np.c_[rhs, mot(moves[te])[:, 1:]]
    pub = standard(public, tr)
    qr = pub(public[tr])
    w = np.stack([logistic(qr, 1 - buy[tr, 0]), logistic(qr, buy[tr, 2])], 1)
    high, low = np.sort(expit(pub(public[te]) @ w), axis=1).T
    b = np.c_[1 - low, low - high, high]
    count = end[tr]
    size = 2 * np.sqrt(np.minimum(US, THEM)).astype("f")
    now = size[initial]
    q = buy[tr] * now[tr, None]

    def conversion(train, test):
        w = logistic(np.c_[train, q, VALUE[count]], y[tr])
        b = (test @ w[:-9])[:, None, None] + w[None, -9:-6, None] * now[te, None, None]
        return expit(b + VALUE @ w[-6:])

    price = conversion(lhs, rhs)
    scores = {}
    ids, branch, last, next_enemy = seq[:, tr[seq[0]]]
    local = np.cumsum(tr)[ids] - 1
    assert np.array_equal(np.flatnonzero(tr)[local], ids)
    live = (US[branch] > 0) & (THEM[branch] > 0)
    start = np.r_[True, ids[1:] != ids[:-1]]
    np.testing.assert_array_equal(ids[start], np.flatnonzero(tr))
    np.testing.assert_array_equal(branch[start], count)
    card = np.c_[VALUE, US + THEM, (US == THEM), np.abs(US - THEM), np.minimum(US, THEM) <= 2].astype("f")
    core = [0, 1, 2, 8, 10, 12, 13, 21, 22, 23]

    cnt = np.bincount(initial[tr], minlength=36)
    thick = np.minimum(US, THEM) >= 3
    hits = np.bincount(initial[tr], thick[count], minlength=36)
    freq = np.divide(hits, cnt, out=thick.astype(float), where=cnt > 0)[initial[te]]
    scale = np.maximum(size, 2)

    def path_price(left, right):
        design = np.c_[left[local], buy[ids] * scale[branch, None], card[branch]]

        def fit(mask, target):
            w = logistic(design[mask], target[mask].astype("f"))
            n = left.shape[1]
            return expit((right @ w[:n])[:, None, None] + w[None, n : n + 3, None] * scale + card @ w[n + 3 :])

        stop = fit(live, last)
        settle = fit(last > 0, y[ids])
        edge = fit(last == 0, next_enemy)
        pool = fit(np.ones_like(live), y[ids])
        roll = recurse(stop, settle, edge)
        return pool * (1 - freq[:, None, None]) + roll * freq[:, None, None]

    norm = standard(extra, tr)
    l, r = norm(extra[tr])[:, 1:] * 0.5, norm(extra[te])[:, 1:] * 0.5
    blend = 0.5 * (price + path_price(np.c_[lhs[:, core], l], np.c_[rhs[:, core], r]))
    variants = {}
    for name, raw in report.items():
        norm = standard(raw, tr)
        variants[name] = (norm(raw[tr])[:, 1:] * 0.7, norm(raw[te])[:, 1:] * 0.7)
    hurt, down, helped = fate[tr, :3].T
    pr = corrected(a, v, hurt, np.zeros_like(hurt), buy[tr], variants)
    pk = corrected(a, v, down, hurt, buy[tr], variants)
    pair = np.c_[a, 4 * buy[tr], 3 * hurt].astype("f")
    w = logistic(pair[down > 0], helped[down > 0])
    eta = (v @ w[:-4])[:, None] + 4 * w[None, -4:-1]
    ph = expit(np.stack([eta, eta + 3 * w[-1]], axis=2))
    states = (3 * hurt + down + helped).astype(int)
    branch = 3 * states + fate[tr, 4].astype(int)
    net = rest(a, v, buy[tr], fate[tr], states, x[te, 1])
    law = expand(code[tr])
    prob, _ = hazard(a, v, buy[tr], branch, initial[tr], code[tr])
    prob *= POSSIBLE[initial[te], None, :]
    # Fold 36 survivor prices into six prices before varying hazards.
    value = np.zeros_like(net, dtype=float).reshape(len(v), 3, 18)
    for k in np.unique(initial[te]):
        idx = initial[te] == k
        value[idx] = blend[idx] @ SHORT[k].T + prob[idx] * (blend[idx] @ (law[k] - SHORT[k]).T)
    final = (value.reshape(net.shape) * net).sum(3).reshape(len(v), 3, 2, 3)
    for key in [*pr, "victim_only", "shooter_only"]:
        p1 = pr[{"victim_only": "shared", "shooter_only": "base"}.get(key, key)][:, :, 0]
        p2 = pk[{"victim_only": "base", "shooter_only": "shared"}.get(key, key)]
        u = np.stack([1 - p1, p1], axis=2) * b[:, :, None]
        q = np.stack([1 - p2, p2 * (1 - ph), p2 * ph], axis=3) * u[:, :, :, None]
        scores[key] = (q * final).sum((1, 2, 3))
        scores["victim_" + key] = (p1 * b).sum(1)
        scores["opponent_" + key] = (p2 * u).sum((1, 2))
    return scores


def score(age, s, t, scope, idx, bank, rows, task, target_labels):
    table = t["frame"].iloc[idx].reset_index(drop=True)
    y = target_labels[idx].astype(float)
    w = np.ones(len(idx))
    if scope == "equal_round":
        _, inv, n = np.unique(t["r"][idx], return_inverse=True, return_counts=True)
        w = 1 / n[inv]
    w = w / w.sum()

    pairs = [("base", "shared"), ("count", "shared"), ("personal", "shared")]
    if scope == "all":
        pairs.extend([(k, "shared") for k in ("earlier", "swap", "spin", "frozen")])
        pairs.extend([("base", k) for k in ("count", "personal", "victim_only", "shooter_only")])
    losses = {}
    for key, q in bank.items():
        p = q[idx]
        target = y
        b = (p - target) ** 2
        log = -np.log(np.where(target, p, 1 - p).clip(1e-8))
        ece = abs(np.bincount(np.minimum(9, (10 * p).astype(int)), w * (target - p))).sum()
        losses[key] = b, log, ece

    def diff(k):
        return np.column_stack([losses[a][k] - losses[b][k] for a, b in pairs])

    ci = intervals(table, w, diff(0))
    for j, (a, b) in enumerate(pairs):
        rows.append(
            dict(
                age=age,
                task=task,
                split=s,
                scope=scope,
                ref=a,
                model=b,
                n=len(y),
                series=table.series.nunique(),
                rounds=len(np.unique(t["r"][idx])),
                base=w @ losses[a][0],
                brier=w @ losses[b][0],
                gain=w @ diff(0)[:, j],
                low=ci["series_low"][j],
                high=ci["series_high"][j],
                up=ci["series_up"][j],
                omit=ci["series_omit_min"][j],
                logloss=w @ losses[b][1],
                log_gain=w @ diff(1)[:, j],
                ece=losses[b][2],
                ref_ece=losses[a][2],
                rate=w @ y,
                mean=w @ bank[b][idx],
            )
        )


def main():
    data = dataset()
    grid = {age: build(data, age) for age in (0, 16, 32)}
    rows = []
    for age, t in grid.items():
        z = arrays(data, t, age)
        seq = paths(t, z[-2], data[-1])
        series = t["frame"].series.to_numpy()
        ids = series[np.unique(t["group"], return_index=True)[1]]
        t["folds"]["map_series"] = [(a & ~np.isin(ids, ids[b]), b) for a, b in t["folds"]["maps"]]
        n, m = z[0][:, :2].T
        idx = np.arange(len(n))
        one = first(t["r"] * 2 + t["side"], t["tick"], idx * 0, n > 0)
        masks = dict(
            all=idx,
            first=one,
            equal_round=idx,
            thin=idx[np.minimum(n, m) <= 2],
            full=idx[(n == 5) & (m == 5)],
            equal=idx[n == m],
            ahead=idx[n > m],
            behind=idx[n < m],
            solo=idx[m == 1],
        )
        masks["three"] = idx[np.minimum(n, m) == 3]
        extra = access(t, data[0], age)["reach"]
        report = cues(data, t, age)
        masks.update(reported=idx[report["count"][:, 0] > 0], rear=idx[report["personal"][:, 4] < -0.5])
        masks.update(attack=idx[t["side"] == 0], defend=idx[t["side"] == 1], late=idx[t["clock"] > 70])
        if age < 32:
            masks.update(new=idx[~episode(t).isin(episode(grid[32]))], fresh_round=idx[~np.isin(t["r"], grid[32]["r"])])
        for s, folds in t["folds"].items():
            output = {}
            cover = np.zeros(len(series), int)
            for train, test in folds:
                tr, te = train[t["group"]], test[t["group"]]
                assert not np.any(tr & te)
                if s != "maps":
                    assert not np.intersect1d(series[tr], series[te]).size
                cover[te] += 1
                preds = project(z, tr, te, seq, extra, report)
                for key, val in preds.items():
                    output.setdefault(key, np.zeros(len(te)))[te] = val
            assert (cover == 1).all()

            for task, prefix, target in [
                ("win", "", z[-1]),
                ("injured", "victim_", z[4][:, 0]),
                ("attacker", "opponent_", z[4][:, 1]),
            ]:
                bank = {key: output[prefix + key] for key in ["base", *report, "victim_only", "shooter_only"]}
                losses = {k: round(float(np.mean((v - target) ** 2)), 8) for k, v in bank.items()}
                print(age, s, task, losses, flush=True)
                if s == "strict" and task == "win":
                    assert abs(losses["base"] - {0: 0.164331471, 16: 0.162024886, 32: 0.163947418}[age]) < 1e-6
                    ix = np.argmax(abs(bank["shared"] - bank["base"]))
                    print(
                        "example",
                        t["r"][ix],
                        t["tick"][ix],
                        t["v"][ix],
                        report["personal"][ix],
                        bank["base"][ix],
                        bank["shared"][ix],
                        target[ix],
                        z[4][ix],
                        flush=True,
                    )
                for scope, ix in masks.items():
                    if scope == "all" or (
                        s == "strict" and scope in ("first", "equal_round", "rear", "fresh_round", "reported")
                    ):
                        score(age, s, t, scope, ix, bank, rows, task, target)
    pd.DataFrame(rows).to_csv(OUT / "zirconolitevalue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
