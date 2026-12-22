"""Euclase. Measure delay-aware action forecasts at injury.

Primary is summed squared error across directed opponent pairs on
first firearm damage in ticks 1 to 48 or 49 to 128. The matched
Timer baseline uses gun inputs for kill timing only. Action is the
three-state Brier for first shot, harm or neither within 32 ticks,
averaged within clock across living players. Score the return kill
after a death attributed to that edge, including direct predictions
without the conditional survival factor. Fixed series bootstrap on
development only. Round estimates keep Bayberry count prices fixed.
"""

import numpy as np
import pandas as pd
from allanitescore16 import OUT, SPLIT, bank, boot, groups, read
from bastnasitetime16 import labels
from euclasenet16 import TEST, path
from monaziteear16 import EARLY, K, V, targets
from monazitenet16 import features
from monazitenet16 import path as old
from monazitenet16 import read as weapons
from monazitescore16 import predictions


def data():
    z = bank()
    z["time"] = labels(z)
    t = z["t"]
    with np.load(EARLY) as h:
        np.testing.assert_array_equal(h["e"], t["e"])
        z["first"] = np.eye(3)[targets(t, h, True)[..., 0]]
    raw, name = weapons(t)
    z["gun"], z["wait"] = features(t, raw, name)
    return z


def scopes(z):
    masks = groups(z)
    live = z["t"]["live"]
    lock = (z["wait"] > 33) & live
    for k, m in [("wait", lock.any(1)), ("free", ~lock.any(1))]:
        masks[k] = np.flatnonzero(m)
    return masks


def compare(z, p, fn):
    val = fn(p)
    live = z["t"]["live"]
    y = z["hit_y"]
    hit = p["hit"].astype(float)
    assert not hit[~(live[:, K] & live[:, V])].any()
    val["any_hit"] = ((hit.sum(2) - y.sum(2)) ** 2).sum(1)
    val["first_hit"] = ((hit[:, :, 0] - y[:, :, 0]) ** 2).sum(1)
    val["gun_hit"] = val["any_hit"] + val["hit"]
    val["lower_bound"] = np.maximum(0, p["time"][:, :, :, :3].sum(3).reshape(len(hit), 50) - hit[:, :, 0]).sum(1)
    if "turn" in p:
        turn = p["turn"].astype(float)
        assert not turn[~live].any()
        loss = (turn - z["first"]) ** 2
        val["action"] = (loss.sum(2) * live).sum(1) / live.sum(1)
        val["shoot"] = (loss[:, :, 0] * live).sum(1) / live.sum(1)
        val["direct_reply"] = ((p["direct_reply"] - z["reply_y"]) ** 2).sum((1, 2))
    return val


def study(name, where, primary, tests, ref, previous):
    z = data()
    masks = scopes(z)
    stats = {k: boot(z, i) for k, i in masks.items()}
    rows = []
    for s in SPLIT:
        fn, base = predictions(z, s)
        full = compare(z, read(z, s, primary, where), fn)
        prior = read(z, s, ref, previous)
        if s == "strict" and ref == "timer":
            prior = read(z, s, ref, path)
        bankref = {ref: compare(z, prior, fn)}
        if s == "strict":
            for k in tests:
                if k != ref:
                    bankref[k] = compare(z, read(z, s, k, where), fn)
            if "long" in tests:
                bankref["old_long"] = compare(z, read(z, s, "long", old), fn)
        del prior
        bankref.update({k: dict(win=u) for k, u in base.items()})

        def row(a, b, u, w, tag, i, task, s=s):
            rows.append(
                dict(
                    split=s,
                    scope=tag,
                    model=a,
                    ref=b,
                    task=task,
                    n=len(i),
                    score=u[i].mean(),
                    base=w[i].mean(),
                    **stats[tag](w[i] - u[i]),
                )
            )

        for b, loss in bankref.items():
            for tag, i in masks.items():
                if b != ref and tag not in ("all", "active", "first_all", "wait", "multiple"):
                    continue
                for task, w in loss.items():
                    if task in ("peak", "lines") and tag not in (
                        "active",
                        "single",
                        "multiple",
                        "first",
                        "separate",
                        "shared",
                    ):
                        continue
                    if task.startswith("pair") or task.startswith("fall"):
                        continue
                    row(primary, b, full[task], w, tag, i, task)
        row(primary, "direct_reply", full["reply"], full["direct_reply"], "all", masks["all"], "reply")
        if s == "strict" and "long" in tests:
            for task, w in bankref["old_long"].items():
                tag = "active" if task in ("peak", "lines") else "all"
                row("long", "old_long", bankref["long"][task], w, tag, masks[tag], task)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / (name + ".csv"), index=False, float_format="%.10f")
    print(df.query("scope=='all' and task=='hit'").to_string(index=False))


if __name__ == "__main__":
    study("euclasescore", path, "ready", TEST, "timer", old)
