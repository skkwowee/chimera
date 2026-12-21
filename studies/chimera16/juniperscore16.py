"""Does the first damage forecast explain who gets a kill and a trade?

Use 100 candidate first shots plus an outside state for either event.
A kill can still occur in the absence of a unique first injury within
three seconds. Score a three-way race (T, CT, neither) directly and by
integrating the damage paths. Only scopes marked given use a realized
pair or event. Candidate forecasts always use information through pause.
Hold the timing, assignment or reply from Birch fixed to test transfer.
For each pair the direction update preserves combined probability in
each timing window. Value uses frozen Wake continuation predictions.
Fixed development predictions, pointwise series intervals. Positive
gain favors the second model. All panel and model choices exploratory.
"""

import argparse

import numpy as np
import pandas as pd
from birchnet16 import after
from birchnet16 import path as birch
from history16 import OUT, development
from islegrid16 import FILE, I
from junipernet16 import MAIN, SPLITS, TEST, following, path
from larchearly16 import WIN
from larchnet16 import path as larch
from northprior16 import forecast
from oaknet16 import read
from pinescore16 import loss
from shoalgrid16 import REV
from shoalscore16 import checks, event, label
from tarnnet16 import path as tarn
from tarnscore16 import score29
from umberscore16 import replace
from valenet16 import first
from wakenet16 import path as wake


def three(p):
    t, c = p.sum(1).reshape(-1, 2, 25).sum(2).T
    return np.c_[1 - t - c, t, c]


def direction(p):
    x = p.sum(1)
    a, b = x[:, :25], x[:, REV[:25]]
    return np.divide(a, a + b, out=np.full_like(a, 0.5), where=a + b > 0)


def redirect(p, change):
    x = p[:, :, :25]
    y = p[:, :, REV[:25]]
    total = x + y
    new = np.clip(x + change[:, None, :] * total, 0, total)
    u = p.copy()
    u[:, :, :25] = new
    u[:, :, REV[:25]] = total - new
    np.testing.assert_allclose(u.sum(2), p.sum(2), atol=1e-7)
    assert u.min() >= 0
    return u


def damage(p, c, absent):
    b = (p[..., None] * c).sum(1)
    end = (1 - p.sum((1, 2))).clip(min=0)
    same = b[:, :, 1::2].sum(2)
    other = b[:, :, 2::2].sum(2)
    t = np.where(I < 5, same, other).sum(1)
    ct = np.where(I >= 5, same, other).sum(1)
    v = np.c_[b[:, :, 0].sum(1), t, ct] + end[:, None] * absent
    np.testing.assert_allclose(v.sum(1), 1, atol=1.0e-6)
    return v, b.sum(1)


def report(z, d, s, rows):
    mask = z[s + "_test"].any(0)
    r = z["r"][mask]
    frame = d.iloc[r].reset_index(drop=True)
    n = len(r)
    all_ = r >= 0
    with np.load(FILE) as f:
        np.testing.assert_array_equal(r, f["r"][mask])
        pos = f["pos"][mask]
        delay = f["delay"][mask]
    kill, hit = pos[:, :2].T
    typ, side = following(dict(pos=pos))
    one = label(kill, (delay[:, 0] >= 64).astype(int), 2)
    two = label(hit, (delay[:, 1] >= 64).astype(int), 2)
    goal = np.eye(29)[z["code"][mask]]
    target = np.eye(6)[z["target"][mask]]
    y = np.eye(3)[side]
    np.testing.assert_allclose(three(one), y)

    def get(file, k):
        with np.load(file) as f:
            np.testing.assert_array_equal(r, f["r"])
            return f[k].astype(float)

    old = first(s, r)
    mix = np.mean([get(birch(s, k), "p260") for k in ("line", "sync", "direct")], 0).reshape(n, 2, 2, 50).sum(2)
    base = 0.5 * (old + replace(old, mix))
    basehit = 0.5 * (get(birch(s, "line"), "hit260") + get(birch(s, "sync"), "hit260"))
    prior = 0.25 * sum(
        get(f, "cond") for f in [larch(s, "linked"), tarn(s, "current"), after(s, "sync"), after(s, "line")]
    )
    guard = get(wake(s, "joint"), "fight")
    price = get(wake(s, "joint"), "byfight")
    with np.load(OUT / f"lindenflow-{s}-direction-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        north = f["north"]
        shift = f["blend"] - north
        raw = get(OUT / f"northprior-{s}-local.npz", "edge_blend")
        np.testing.assert_allclose(direction(raw)[f["mass"] > 1e-7], north[f["mass"] > 1e-7], atol=1e-5)
        np.testing.assert_allclose(replace(raw, base), base, atol=1e-6)
    mass = dict(birch=base, inventory=redirect(base, shift))
    harm = dict(birch=basehit)
    answers = {"birch": prior}
    conv = {}
    tri = {}
    given = {}
    for k in MAIN + (TEST if s == "strict" else ()):
        with np.load(path(s, k)) as f:
            np.testing.assert_array_equal(r, f["r"])
            mass[k] = f["kill"].astype(float)
            if "hurt" in f:
                harm[k] = f["hurt"].astype(float)
            if "cond" in f:
                answers[k] = f["cond"].astype(float)
            if "after" in f:
                a = f["after"].astype(float)
                b = f["absent"].astype(float)
                tri[k + "_path"], conv[k] = damage(harm[k], a, b)
                u = a[np.arange(n), (delay[:, 1] >= 64).astype(int), np.minimum(hit, 49)]
                given[k] = ((u - np.eye(7)[typ]) ** 2).sum(1)
                if k == "joint":
                    tri["old_path"], conv["old_path"] = damage(basehit, a, b)
    for bank in [mass, harm, answers]:
        bank["pool"] = 0.5 * (bank["joint"] + bank["plain"])
    mass["turn"] = redirect(base, 0.25 * (direction(mass["pool"]) - direction(base)))
    mass["both"] = 0.5 * (mass["turn"] + mass["inventory"])
    mass["tempo"] = 0.5 * (replace(base, mass["pool"]) + base)
    mass["half"] = 0.5 * (mass["pool"] + base)
    harm["half"] = 0.5 * (harm["pool"] + basehit)
    tri.update({k: three(v) for k, v in mass.items()})
    tri["hybrid"] = 0.5 * (tri["joint"] + tri["joint_path"])
    tri["quarter"] = 0.75 * tri["birch"] + 0.25 * tri["joint_path"]
    controls = [(k, "joint") for k in TEST] if s == "strict" else []
    core = [("plain", "joint"), ("birch", "joint"), ("birch", "pool"), ("birch", "half"), ("solo", "joint")] + controls
    ext = [("birch", k) for k in ("turn", "inventory", "tempo", "both")] + [("inventory", "both")]
    for scope, bank, actual, observed in [("kill", mass, one, kill), ("hurt", harm, two, hit)]:
        tests = core + ext if scope == "kill" else [v for v in core if v[0] in harm]
        checks(rows, s, frame, scope, {k: event(v, actual) for k, v in bank.items()}, tests, all_, "clock")
        who = np.r_[np.arange(25), REV[25:], 0][observed]
        pairs = {}
        for k, p in bank.items():
            q = direction(p)
            pairs[k] = dict(direction=(q[np.arange(n), who] - (observed < 25)) ** 2)
        checks(rows, s, frame, "given_" + scope, pairs, tests, observed < 50, "clock")

    def orient(q):
        err = q - y
        return dict(side=(err**2).sum(1), t=err[:, 1] ** 2, ct=err[:, 2] ** 2, any=err[:, 0] ** 2)

    chain = [
        ("joint", "joint_path"),
        ("birch", "joint_path"),
        ("old_path", "joint_path"),
        ("joint", "hybrid"),
        ("plain_path", "joint_path"),
        ("birch", "quarter"),
    ]
    checks(rows, s, frame, "opener", {k: orient(q) for k, q in tri.items()}, core + ext + chain, all_, "clock")

    def paths(q):
        e = q - np.eye(7)[typ] * (hit < 50)[:, None]
        return dict(
            link=(e**2).sum(1) + e.sum(1) ** 2,
            finish=e[:, 1] ** 2,
            reverse=e[:, 2] ** 2,
            help=e[:, 3] ** 2,
            cover=e[:, 4] ** 2,
        )

    compare = [("plain", "joint")] + [(k, b) for k, b in controls if k in given]
    checks(
        rows, s, frame, "link", {k: paths(v) for k, v in conv.items()}, compare + [("old_path", "joint")], all_, "clock"
    )
    checks(rows, s, frame, "given_hit", {k: dict(link=v) for k, v in given.items()}, compare, hit < 50, "clock")

    def combine(x, u):
        return 0.9 * forecast(x, u) + 0.1 * guard

    laws = {k: combine(mass[k], prior) for k in mass}
    np.testing.assert_allclose(laws["birch"], get(OUT / f"birchscore-{s}-local.npz", "half"), atol=1.0e-6)
    for k, v in answers.items():
        if k == "birch":
            continue
        laws["reply_" + k] = combine(base, v)
    laws["mixed"] = combine(mass["both"], 0.75 * prior + 0.25 * answers["pool"])
    laws["all"] = combine(mass["joint"], answers["joint"])
    pairs = core + ext + [("birch", k) for k in ("all", "reply_joint", "reply_pool", "mixed")] + [("both", "mixed")]
    pairs += [("reply_" + k, "reply_joint") for k in answers if k not in ("joint", "birch")]
    checks(rows, s, frame, "sequence", {k: score29(q, goal) for k, q in laws.items()}, pairs, all_, "clock")
    chosen = ["birch", "inventory", "turn", "tempo", "both", "mixed", "all", "half", "reply_pool"]
    values = {k: (laws[k][:, :, None] * price).sum(1) for k in chosen}
    for policy in ("review", "clock"):
        checks(
            rows,
            s,
            frame,
            "continuation",
            {k: loss(v, target) for k, v in values.items()},
            [("birch", k) for k in chosen[1:]],
            all_,
            policy,
        )
    save = {k: v @ WIN for k, v in values.items()}
    np.savez(
        OUT / f"juniperscore-{s}-local.npz",
        r=r,
        **save,
        sequence=laws["mixed"],
        fight=laws["both"],
        injury=harm["pool"],
        opening=mass["both"],
        damage_path=tri["joint_path"],
        outside=tri["birch"],
    )
    print(s, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    args = parser.parse_args()
    rows = []
    d = development()[0]
    z = read()
    for s in [args.split] if args.split else SPLITS:
        report(z, d, s, rows)
    name = "juniperscore-trial" if args.split else "juniperscore"
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False, float_format="%.10f")
