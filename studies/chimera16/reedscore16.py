"""Where does extra combat detail help?

Compare the five-second fight, possible trade, timing, actor outcomes,
site state, and joint 15s and round forecasts on the same pauses.
Positive changes favor the model. Tests of Reed's new coverage block
hold input width fixed against blank. Quay pure uses the same inputs
as Reed joint. Keel's directed pair model supplies an alternate fight
distribution. Compare recombination of three-seed mean probabilities
and mean branch outcomes to replacing that distribution with Keel.
Standard predictions first integrate each seed then average. Compare to
North's timing blend and Pine's no-extra-cue timing. Transfer Reedearly
short-handed calibration to Quay's fixed and the new resolution forecasts.
Linked and balanced allocate 25% or 10% of the Pine timing distribution
to Guard, mixed does the same at 25% on North. Move holds the calibrated
winner while payoff also transfers the change in marginal win odds.

At the final layer substitute a new pair for Quay inside Oak's fixed
blend. Keep Quay's phase-adjusted round winner unless changing odds
explicitly. Corrections and controls are exploratory. Series intervals
are pointwise at fixed forecasts. Development panels overlap.
"""

import argparse

import numpy as np
import pandas as pd
from history16 import OUT, development
from keelnet16 import path as directed
from keelvalue16 import join
from larchearly16 import LINK, WIN, joint
from oakmix16 import reconcile
from oaknet16 import path as oak
from pineprice16 import mass
from pinescore16 import add, compare, loss
from quaynet16 import path as previous
from reedguard16 import MAIN as MORE
from reedguard16 import TEST as CHECK
from reednet16 import EARLY, FIGHT, MAIN, RESPONSE, SPLITS, TEST, inputs, path


def run(z, a, d, split, rows, core):
    use = z[split + "_test"].any(0)
    r = z["r"][use]
    truth = np.eye(6)[z["target"][use]]
    frame = d.iloc[r].reset_index(drop=True)
    live = z["live"][use]
    labels = a["aux"][use]
    close = z["known"][use]
    code = z["code"][use]
    tar = np.eye(29)[code]
    site = np.eye(7)[z["site"][use]]
    eye = np.eye(5)[FIGHT]
    book = {}
    pred = {}

    def combat(p):
        np.testing.assert_allclose(p.sum(1), 1.0, atol=2e-6)
        if p.shape[1] == 5:
            return dict(fight=np.square(p - tar @ eye).sum(1))
        e = p - tar
        return dict(
            fight=np.square(e @ eye).sum(1),
            sequence=np.square(e).sum(1),
            early=(e @ EARLY) ** 2,
            trade=(e @ (RESPONSE == 2)) ** 2,
            run=(e @ (RESPONSE == 1)) ** 2,
            falls=(e @ (FIGHT >= 3)) ** 2,
        )

    with np.load(directed(split, "root")) as f:
        np.testing.assert_array_equal(f["r"], r)
        q = f["joint240"].reshape(len(r), 28).astype(float)
        keel = np.c_[1 - q.sum(1), q]
        assert keel.min() >= -1e-6
    book["keel"] = combat(keel)
    with np.load(OUT / f"northscore-{split}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        north = 0.5 * (f["law_blend"] + f["law_timing"])
        np.testing.assert_allclose(combat(north)["sequence"], f["sequence_halftiming"], atol=1e-7)
    cube, rest = mass(split, r)
    pine = np.c_[rest, join(cube).reshape(len(r), 28)]
    book["north"] = combat(north)
    book["pine"] = combat(pine)
    keys = MAIN + (TEST if split == "strict" else ())
    more = () if core else MORE + (CHECK if split == "strict" else ())
    for k in keys + more + ("quay", "quay_pure", "quay_round", "oak", "oak_round"):
        if k.startswith("oak"):
            file = oak(split, "joint" if k == "oak" else "round")
        elif k.startswith("quay"):
            file = previous(split, "joint" if k == "quay" else k[5:])
        else:
            file = path(split, k)
        with np.load(file) as f:
            np.testing.assert_array_equal(f["r"], r)
            direct = f["direct"].astype(float)
            if k.endswith("pure"):
                book[k] = loss(direct, truth)
                continue
            pred[k] = f["chain"].astype(float).sum(1)
            if k in ("oak", "oak_round", "quay_round"):
                continue
            book["direct_" + k] = loss(direct, truth)
            book[k] = loss(pred[k], truth)
            x = f["actor"].astype(float)
            if k == "quay":
                cross = f["cross"].astype(float)
                site_mass = cross.sum(1)
                fight = cross.sum(2)
            else:
                site_mass = f["site"].astype(float)
                fight = f["fight"].astype(float)
            if k == "guard":
                book["mixed"] = combat(0.75 * north + 0.25 * fight)
                by = f["byfight"].astype(float)
                for name, p in [
                    ("linked", 0.75 * pine + 0.25 * fight),
                    ("balanced", 0.9 * pine + 0.1 * fight),
                    ("guard_mean", fight),
                ]:
                    v = (p[:, :, None] * by).sum(1)
                    book[name] = dict(**loss(v, truth), **combat(p))
                    pred[name] = v
            if k == "joint":
                by = f["byfight"].astype(float)
                for label, u in [
                    ("rejoin", fight),
                    ("replace", keel),
                    ("half", 0.5 * (fight + keel)),
                    ("shared", 0.75 * north + 0.25 * fight),
                    ("priced", pine),
                ]:
                    p = (u[:, :, None] * by).sum(1)
                    book[label] = dict(**loss(p, truth), **combat(u))
                    pred[label] = p
            book[k].update(site=np.square(site_mass - site).sum(1), **combat(fight))
            for j, task in enumerate(("near", "death", "held", "gap", "give", "take", "open", "traded")):
                if j >= x.shape[2] or (j >= 4 and k == "four"):
                    break
                valid = live if j not in (2, 3) else (live & (np.arange(10) < 5))
                e = np.square(x[:, :, j] - labels[:, :, j])
                book[k][task] = (e * valid).sum(1) / valid.sum(1)
    for task in book["joint"]:
        vals = {k: v[task] for k, v in book.items() if task in v}
        tests = [(k, "joint") for k in ("quay", "quay_pure", "direct_joint", "round", "keel", *TEST)]
        tests += [
            ("north", "joint"),
            ("north", "guard"),
            ("north", "shared"),
            ("north", "mixed"),
            ("north", "pine"),
            ("pine", "linked"),
            ("pine", "balanced"),
            ("guard_mean", "linked"),
            ("rejoin", "priced"),
            ("keel", "half"),
            ("rejoin", "replace"),
            ("rejoin", "half"),
        ]
        tests += [(k, "guard") for k in ("joint", "blank", "pure", "direct_guard", "keel", *CHECK)]
        tests = [(a, b) for a, b in tests if a in vals and b in vals]
        mask = close if task in ("site", "near") else r >= 0
        compare(rows, split, "review", "network", task, frame, vals, tests, mask)
        if task in ("win", "sequence", "resolution", "trade") and split == "strict":
            key = (z["near"][use, :5] <= 850).any(1)
            compare(rows, split, "review", "approach", task, frame, vals, tests, key)
    old = (pred["quay"] + pred["quay_round"]) * 0.5
    reed = (pred["joint"] + pred["round"]) * 0.5
    earlier = (pred["oak"] + pred["oak_round"]) * 0.5
    candidates = {"reed": reed, "pair": (reed + old) * 0.5, "opponent": (pred["replace"] + pred["round"]) * 0.5}
    if not core:
        candidates.update(
            linked=(pred["linked"] + pred["round"]) * 0.5,
            guard=(pred["guard"] + pred["round"]) * 0.5,
            wide=(pred["blank"] + pred["round"]) * 0.5,
            pool=(old + reed + pred["guard"]) * 0.3333333333333333,
        )
    for policy in ("review", "clock"):

        def read(name, key, policy=policy):
            with np.load(OUT / f"{name}-{split}-{policy}-local.npz") as f:
                np.testing.assert_array_equal(f["r"], r)
                return f[key]

        ref = read("quayscore", "fixed")
        early = read("oakearly", "both")
        prior = read("quayearly", "phase_full")
        before = reconcile(early, (earlier + old) * 0.5)

        def restore(p, prior=prior):
            flow = p @ LINK
            v = p[:, [1, 3]] / flow[:, :2].clip(min=1e-10)
            return joint(flow, v, prior @ WIN)

        np.testing.assert_allclose(restore(before), ref, atol=1e-7)
        sharper = read("reedearly", "slope20")
        bank = dict(quay=ref)

        def sharpened(p, sharper=sharper):
            flow = p @ LINK
            return joint(flow, p[:, [1, 3]] / flow[:, :2].clip(min=1e-10), sharper @ WIN)

        bank["short"] = sharpened(ref)

        for key, p in candidates.items():
            net = reconcile(early, (earlier + p) * 0.5)
            bank[key] = restore(net)
            bank["shift_" + key] = add(net, before, prior)
        bank["active"] = sharpened(bank["reed"])
        if not core:
            bank["move"] = sharpened(bank["linked"])
            bank["payoff"] = add(reconcile(early, (earlier + candidates["linked"]) * 0.5), before, sharper)
        for v in bank.values():
            np.testing.assert_allclose(v.sum(1), 1.0, atol=1e-6)
            assert v.min() > -1e-7 and v[z["left"][use] <= 15, :2].max() < 1e-7
        if not core:
            np.savez(OUT / f"reedscore-{split}-{policy}-local.npz", r=r, **bank)
        estimates = {k: loss(v, truth) for k, v in bank.items()}
        pairs = [("quay", k) for k in bank if k != "quay"]
        if not core:
            pairs += [("wide", "guard"), ("reed", "guard"), ("short", "move"), ("short", "payoff")]
        for task in estimates["quay"]:
            delta = {k: v[task] for k, v in estimates.items()}
            compare(rows, split, policy, "all", task, frame, delta, pairs, r >= 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--core", action="store_true")
    core = p.parse_args().core
    z, a = inputs()
    d = development()[0]
    rows = []
    for split in SPLITS:
        run(z, a, d, split, rows, core)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / ("reedbase.csv" if core else "reedscore.csv"), index=False, float_format="%.10f")
    print(
        t.query(
            "split=='strict' and policy=='review' and scope!='approach' "
            "and ref in ['quay','keel','blank'] and model in ['joint','guard','reed','pool'] "
            "and task in ['sequence','win','resolution','site','fight','death','give','trade']"
        )
        .iloc[:, :14]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
