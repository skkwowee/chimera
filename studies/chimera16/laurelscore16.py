"""Laurel. Score shooter order, opening damage, trades and T win.

One vote per clock. Fixed primary is Sequence vs Timer for order
on active strict clocks. Active requires a gunshot by a still living
player and no opposing firearm HP by anyone in the last second.
Pristine additionally excludes earlier deaths and earlier opposing
gun damage since freeze. Burst requires at least one active shooter
with two previous regular gaps and elapsed below the latest gap.
First takes the earliest active pause per round. Quiet has no recent
damage and no recent shot by any living player.

Sum squared errors for categorical tasks, with silence and ties
retained. Individual timing scores average over live slots. Use the
same Jarrah Simple conditional prices for all models. Positive gain
favors Sequence. Fixed ten-bin error on any shot, unique pick, short
damage and win. Series intervals hold fitted predictions fixed.
Development only. No calibration parameters trained on held outcomes.
"""

import numpy as np
import pandas as pd
import torch
from cedarview16 import first
from history16 import OUT, development
from irokobank16 import BANK
from kauribank16 import FILE
from kauriscore16 import enrich, pair
from kauriscore16 import read as oldread
from kauriscore16 import truth as oldtruth
from laurelbank16 import FILE as CUE
from laurelbank16 import path as lawpath
from laurelnet16 import MAIN, SPLITS, TEST, Race, path
from rotateroute16 import bootstrap


def scopes(t, z):
    n = len(t["r"])
    log = np.load(OUT / "popfire-local.npz")["events"]
    r, clock, i, j, gun, kind, amount = log.T
    hit = (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (gun == 1) & (kind == 0) & (amount > 0)
    when = np.full(max(t["g"].max(), r.max()) + 1, 10**9)
    np.minimum.at(when, r[hit], clock[hit])
    before = (when[t["g"]] > t["clock"]) & t["live"].all(1)
    active = z["clean"] & z["recent"]
    x = np.flatnonzero(active)
    burst = ((z["ages"][:, :, 0] < z["last"]) & (z["previous"] > 0) & t["live"]).any(1)
    return dict(
        active=x,
        all=np.arange(n),
        first=x[first(t["g"][x], t["clock"][x], -x)],
        pristine=np.flatnonzero(active & before),
        burst=np.flatnonzero(active & burst),
        quiet=np.flatnonzero(~z["recent"] & z["clean"]),
        hurt=np.flatnonzero(~z["clean"]),
    )


def truth(t, g, z):
    y = oldtruth(t, g)
    short = np.where((g["hp"] > 0) & (g["lag"] <= 8), g["first"], 50)
    y.update(
        order=np.eye(12)[z["first"]],
        short=np.eye(51)[short],
        shot=(z["first"] < 11).astype(float),
        impact=(short < 50).astype(float),
        timing=np.eye(9)[z["target"]],
    )
    return y


def compete(q):
    # Independently enumerate each shooter and tick, avoiding logs.
    spare = 1.0 - q[:, :, :8].cumsum(2)
    top = np.stack([(q[:, j, :8] * np.delete(spare, j, axis=1).prod(1)).sum(1) for j in range(10)], 1)
    none = q[:, :, 8].prod(1)
    return np.c_[top, 1 - top.sum(1) - none, none]


def read(t, z, s, k, value):
    with np.load(path(s, k)) as f:
        np.testing.assert_array_equal(f["r"], t["r"])
        v = f["pred"].astype(float)
    p = pair(v[:, :51])
    p.update(
        gun=v[:, 173:194],
        exchange=np.c_[v[:, 51:151].reshape(-1, 50, 2).sum(2), v[:, 151]],
        start=v[:, 51:152],
        order=v[:, 274:286],
        shot=1 - v[:, 285],
        short=v[:, 310:361],
        impact=1 - v[:, 360],
        timing=v[:, 361:].reshape(-1, 10, 9),
    )
    if k == "sequence":
        # The race at the mean clock can differ from the mean of
        # the three network races. Raw empirical clocks have no seed.
        with np.load(lawpath(s)) as f:
            idx = f["hold"].argmax(0)
            q = f["sequence"][idx[:, None], f["lookup"]].astype(float)
            q[~t["live"]] = np.eye(9)[8]
        np.testing.assert_allclose(compete(q), v[:, 298:310], atol=3e-6)
        clock = p["timing"]
        impl = Race.race(None, torch.from_numpy(clock)[None])[0].numpy()
        np.testing.assert_allclose(compete(clock), impl, atol=3e-6)
        assert (p["order"][:, :10] <= clock[:, :, :8].sum(2) + 2.0e-6).all()
    enrich(p, value["simple_price"], v[:, 156:163], v[:, 194:274].reshape(-1, 10, 8))
    return p, v[:, 286:298], v[:, 298:310]


def evaluate(t, g, z, d, split, y, rows):
    with np.load(OUT / f"jarrahvalue-{split}-local.npz") as f:
        value = dict(f)
    errors = {}
    order = {}
    main = None
    groups = scopes(t, z)

    def store(key, p):
        errors[key] = {}
        for task, v in p.items():
            if task not in (
                "timing",
                "order",
                "shot",
                "short",
                "impact",
                "pair",
                "death",
                "trade",
                "safe",
                "win",
                "exchange",
                "gun",
                "slot_fire",
                "slot_hit",
                "slot_die",
                "slot_kill",
            ):
                continue
            if task == "order":
                order[key] = v
            err = (y[task] - v) ** 2
            if v.ndim >= 2 and not task.startswith("slot_"):
                np.testing.assert_allclose(v.sum(-1), 1, atol=2.0e-6)
                err = err.sum(-1)
            if err.ndim == 2:
                err = (err * t["live"]).sum(1) / t["live"].sum(1)
            errors[key][task] = err

    for k in MAIN + (TEST if split == "strict" else ()):
        p, direct, prior = read(t, z, split, k, value)
        store(k, p)
        if k == "sequence":
            main = p
            store("parallel", dict(order=direct, shot=1 - direct[:, 11]))
            avg = compete(p["timing"]).clip(0.0, 1.0)
            store("averaged", dict(order=avg, shot=1 - avg[:, 11]))
        if k in MAIN + ("period", "family", "rhythm"):
            store(k + "_raw", dict(order=prior, shot=1 - prior[:, 11]))
    store("kauri", oldread(t, split, "direct", value))
    store("roster", dict(win=value["simple_direct"]))
    for name, ix in groups.items():
        boot = bootstrap(d, t["r"][ix])
        for ref, out in errors.items():
            for task, v in out.items():
                if ref == "sequence":
                    continue
                if name not in ("active", "all") and (
                    task not in ("order", "impact", "win", "trade")
                    or ref not in ("timer", "age", "period", "parallel", "sequence_raw", "roster")
                ):
                    continue
                a, b = v[ix], errors["sequence"][task][ix]
                rows.append(
                    dict(
                        split=split,
                        scope=name,
                        task=task,
                        model="sequence",
                        ref=ref,
                        n=len(ix),
                        base=a.mean(),
                        score=b.mean(),
                        **boot(a - b),
                    )
                )
        for key, v in order.items():
            if name not in ("active", "all") and key not in MAIN:
                continue
            p = v[ix]
            target = z["first"][ix]
            correct = p.argmax(1) == target
            unique = p[:, :10].argmax(1) == target
            err = np.bincount((10 * p[:, :10].max(1)).astype(int).clip(0, 9), p[:, :10].max(1) - unique)
            nll = -np.log(p[np.arange(len(ix)), target].clip(1e-8, 1))
            rows.append(
                dict(
                    split=split,
                    scope=name,
                    task="pick",
                    model=key,
                    n=len(ix),
                    nll=nll.mean(),
                    events=(target < 10).sum(),
                    hits=unique.sum(),
                    accuracy=correct.mean(),
                    ece=abs(err).sum() / len(ix),
                    base=unique.mean(),
                    score=p[:, :10].max(1).mean(),
                )
            )
        for task in ("shot", "impact", "win", "trade"):
            a, b = y[task][ix], main[task][ix]
            err = np.bincount((10 * b).astype(int).clip(0, 9), b - a)
            rows.append(
                dict(
                    split=split,
                    scope=name,
                    task="cal_" + task,
                    model="sequence",
                    n=len(ix),
                    events=a.sum(),
                    score=b.mean(),
                    base=a.mean(),
                    ece=abs(err).sum() / len(ix),
                )
            )
    if split == "strict":
        np.savez(
            OUT / "laurelscore-local.npz",
            r=t["r"],
            active=groups["active"],
            timer=order["timer"],
            raw=order["sequence_raw"],
            **main,
        )


def main():
    d = development()[0]
    with np.load(BANK) as f:
        t = dict(f)
    with np.load(CUE) as f:
        z = dict(f)
    with np.load(FILE) as f:
        g = dict(f)
    y = truth(t, g, z)
    rows = []
    for s in SPLITS:
        evaluate(t, g, z, d, s, y, rows)
        print(s, flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "laurelscore.csv", index=False, float_format="%.9f")
    print(frame.query("scope=='active' and task=='order' and ref=='timer'").to_string(index=False))


if __name__ == "__main__":
    main()
