"""Incremental value of demo events before counterfire. Hold speaker geometry
at -1. Split shooter trigger, other gunshots, incoming damage and steps."""

import numpy as np
import pandas as pd
from crocoitepivothelp16 import at, degrees, development, events, g, opening, prepare, responses, roll, sample
from crocoitepivotscore16 import fit, m, scopes, score, units


def features(z, b, r, u, make):
    q, _ = opening(z)
    a = at(z, -1)[q]
    p = at(z, 16)[q]
    row = np.arange(len(q))
    slot = np.arange(10)
    opp = slot[:, None] // 5 != slot // 5
    count = events(z)
    d = np.linalg.norm(a[:, :, None, :3] - a[:, None, :, :3], axis=3)
    peer = roll(np.ones_like(d[:, :, 0], bool))
    ally = (slot // 5 == b["j"][:, None] // 5) & (slot != b["j"][:, None])
    listener = roll(ally)
    # Only the listener turns. Hold positions at their pre-hit locations.
    locked = a.copy()
    locked[:, :, 3:5] = p[:, :, 3:5]
    turn = degrees(a) - degrees(locked)
    trigger = slot == b["i"][:, None]
    geom = make("mute")[:, :-6]

    def build(mode):
        end = -16 if mode == "old" else -1 if mode == "prior" else 0
        if mode == "geom":
            return geom
        terms = []
        for name in ("shot", "take", "step"):
            src = count(name, end - 16, end)[q] > 0
            if mode == "no" + name:
                continue
            if mode == "trigger":
                src = trigger if name == "shot" else src & False
            if mode == "remove" and name == "shot":
                src = src & ~trigger
            if mode == "source":
                src = src[row[:, None], peer]
            close = np.exp(-d / (800 if name == "step" else 1600)) * src[:, None]
            if mode == "flat":
                close = np.broadcast_to(src[:, None], d.shape)
            for valid in (opp, ~opp & (slot[:, None] != slot)):
                w = close * valid
                terms.append(w.max(2))
                if mode == "turn":
                    terms.append((turn.clip(0, 45) * w).max(2))
        cue = np.stack(terms, 2)
        if mode == "listener":
            cue = cue[row[:, None], listener]
        return np.c_[geom, cue[r, u]]

    return build


def main():
    d = development()[0]
    z = sample()
    b, r, u, make = prepare(z)
    hit, clean, protect, trade, _ = responses(z, b, r, u)
    yes = np.isfinite(hit)
    group = units(b, r, dict(all=yes | ~yes, ct=u >= 5, t=u < 5, damage=np.isin(b["r"][r], scopes(d, b)["damage"][0])))
    rows = []
    build = features(z, b, r, u, make)
    xx = {
        k: build(k)
        for k in (
            "full",
            "geom",
            "listener",
            "source",
            "old",
            "prior",
            "trigger",
            "remove",
            "flat",
            "noshot",
            "notake",
            "nostep",
            "turn",
        )
    }
    for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
        folds = cv[0][:, r], cv[1][:, r]
        loss = {}
        for k, x in xx.items():
            scores = []
            for y in (yes, protect, trade):
                pred = fit(x, y.astype(float), folds)
                scores.append((pred - y) ** 2)
            loss[k] = np.column_stack(scores)
        score(rows, d, group, split, "fixed", loss, ["hit", "protect", "trade"], "full")
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitepivotcue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
