"""Combine adaptation to completed rounds and current inventories.

Start with Rowan online. Combine changes in the two held spectator
forecasts on the probability scale. Reapply the same bounds on
resolved outcomes as Rowan. The GPU controls instead add a
quarter of the held win difference due to earlier-round memory.
Classification changes use unweighted counts. Review and clock losses
and calibration use the corresponding weights, normalized within
each slice. These are overlapping development panels, extensively
searched. Whole-series intervals exclude retraining and selection.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from larchearly16 import LINK, WIN
from lindennet16 import SPLITS, path
from order16 import weights
from shoalscore16 import checks
from yarncheck16 import metrics


def run(rows, d, s, policy):
    with np.load(OUT / f"rowanblend-{s}-{policy}-local.npz") as f:
        r = f["r"]
        online = f["online"]
    frame = d.iloc[r].reset_index(drop=True)
    y = frame.win.to_numpy()
    with np.load(OUT / f"yarnflow-{s}-{policy}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        flow = f["relay_none"] @ LINK

    def clip(a):
        return np.clip(a, flow[:, 3], 1 - flow[:, 2])

    def load(key):
        with np.load(OUT / f"linden{key}-{s}-{policy}-local.npz") as f:
            np.testing.assert_array_equal(r, f["r"])
            np.testing.assert_allclose(online, f["online"])
            return dict(f)

    a, b = load("start"), load("flow")

    def add(i, j):
        return clip(a[i] + b[j] - online)

    bank = dict(
        online=online,
        gate=a["lineup_gate"],
        high=a["confidence"],
        market=b["market"],
        both=add("lineup_gate", "market"),
        full=add("confidence", "market"),
        pooled=add("lineup_twice", "market"),
        prior=add("trained_prior", "market"),
        low=add("lineup_gate", "half"),
        force=add("lineup_gate", "force"),
        utility=add("lineup_gate", "utility"),
        reserve=add("lineup_gate", "reserve"),
        light=add("lineup_gate", "light"),
        center=add("lineup_gate", "map_center"),
        stale=add("lineup_gate", "utility_stale"),
        simple=add("lineup_gate", "simple"),
        early=add("lineup_gate", "both_freeze"),
        cap=add("confidence", "reserve"),
        frag=add("confidence", "light"),
        narrow=add("score_narrow", "light"),
        taper=add("score_taper", "light"),
    )
    bank.update(
        budget=a["score_narrow"],
        gun=add("score_narrow", "light_only"),
        grenade=add("score_narrow", "frag_only"),
        peer=add("score_narrow", "light_swap"),
        lag=add("score_narrow", "light_old"),
        retain=add("retain_narrow", "light"),
        trained=add("trained_prior", "light"),
        raw=b["light"],
    )
    memory = {}
    for k in ["blank", "team", "player"] + (["wrong", "fixed", "pure", "pure_blank"] if s == "strict" else []):
        with np.load(path(s, k)) as f:
            np.testing.assert_array_equal(r, f["r"])
            memory[k] = f["direct"] @ WIN
            if not k.startswith("pure"):
                memory[k + "_chain"] = f["chain"].sum(1) @ WIN
    for k, p in memory.items():
        ref = "pure_blank" if k == "pure" else ("blank_chain" if k.endswith("_chain") else "blank")
        if k in ("blank", "blank_chain", "pure_blank"):
            continue
        bank[k] = clip(bank["both"] + 0.25 * (p - memory[ref]))
        bank["plus_" + k] = clip(bank["narrow"] + 0.25 * (p - memory[ref]))
    rd = frame["round"].to_numpy()
    bank["regular"] = np.where(rd <= 18, bank["both"], bank["market"])
    bank["smooth"] = clip(online + 4 * online * (1 - online) * (bank["both"] - online))
    book = {k: metrics(y, v) for k, v in bank.items()}
    core = [
        ("online", "both"),
        ("online", "full"),
        ("online", "cap"),
        ("online", "frag"),
        ("online", "narrow"),
        ("online", "light"),
        ("gate", "light"),
        ("high", "frag"),
        ("market", "both"),
        ("gate", "both"),
        ("raw", "narrow"),
        ("budget", "narrow"),
        ("online", "trained"),
    ]
    samples = dict(
        all=r >= 0,
        opening=frame.seconds.to_numpy() == 10,
        first=rd <= 12,
        prefix=rd <= 14,
        late=(rd >= 13) & (rd <= 24),
        tail=(rd >= 19) & (rd <= 24),
        overtime=rd > 24,
        close=abs(online - 0.5) < 0.1,
        extreme=abs(online - 0.5) > 0.35,
        other_maps=~frame["map"].isin(["mirage", "ancient"]).to_numpy(),
    )
    for name, use in samples.items():
        tests = core
        if name == "all":
            tests = (
                core
                + [
                    ("both", k)
                    for k in bank
                    if k not in ("online", "market", "gate", "both") and not k.startswith("plus_")
                ]
                + [("full", "cap"), ("full", "frag")]
                + [
                    ("narrow", k)
                    for k in bank
                    if k.startswith("plus_")
                    or k in ("full", "peer", "lag", "gun", "grenade", "retain", "trained", "taper", "frag")
                ]
            )
        if frame.series[use].nunique() >= 2:
            checks(rows, s, frame, name, book, tests, use, policy)
    if s == "strict":
        for name in frame["map"].unique():
            mask = frame["map"].to_numpy() == name
            if frame.series[mask].nunique() > 1:
                checks(rows, s, frame, name, book, core[:6], mask, policy)
            checks(rows, s, frame, "omit_" + name, book, core[:6], ~mask, policy)
    w = weights(frame) if policy == "review" else np.ones(len(r)) / len(r)
    for k, p in bank.items():
        changed = (p >= 0.5) != (online >= 0.5)
        ece = np.abs(np.bincount(np.minimum(9, (10 * p).astype(int)), w * (y - p))).sum()
        rows.append(
            dict(
                split=s,
                policy=policy,
                model=k,
                scope="calibration",
                task="ece10",
                n=len(r),
                score=ece,
                mean=w @ p,
                observed=w @ y,
                flips=changed.sum(),
                right=((p[changed] >= 0.5) == y[changed]).sum(),
            )
        )
    np.savez(OUT / f"lindenblend-{s}-{policy}-local.npz", r=r, **bank)


if __name__ == "__main__":
    rows = []
    d = development()[0]
    for s in SPLITS:
        for policy in ("review", "clock"):
            run(rows, d, s, policy)
    pd.DataFrame(rows).to_csv(OUT / "lindenblend.csv", index=False, float_format="%.10f")
