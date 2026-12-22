"""Lepidocrocite. Combine learned opponent tables into team forecasts.

For each trade follow-up select disjoint pairs by descending
reciprocal first-source and death probability. Use iterative
proportional fitting to keep each Tempo player marginal fixed.
The nine cross terms only change the association, never the
chance of a specific player taking damage. Convolve the five
tables to score 36 team outcomes. Reuse the frozen branch prices.

Evaluate all readings at the quarter-second clock and separately
the first qualifying one per round, plus the pre-existing high
reciprocal risk slice. Development only. Whole-series intervals
hold all fits fixed. Refits affecting the interaction never change
the Tempo inputs used for the underlying individual forecasts.
"""

import numpy as np
import pandas as pd
from akaganeitelink16 import (
    OUT,
    PRICE,
    TEMPO,
    TRANSITION,
    adjustments,
    assess_one,
    development,
    injury,
    label,
    person,
    projected,
    read,
    selected,
    team,
)
from lepidocrociteopponent16 import FILE, MAIN, TEST


def order(rank):
    a = rank.reshape(-1, 5, 5).copy()
    row = np.arange(len(rank))
    keep = []
    for _ in range(5):
        k = a.reshape(len(a), 25).argmax(1)
        keep.append(k)
        a[row, k // 5, :] = -1
        a[row, :, k % 5] = -1
    u = np.stack(keep, 1)
    for v in (u // 5, u % 5):
        assert (np.sort(v, axis=1) == np.arange(5)).all()
    return u


def match(a, seq, cross):
    row = np.arange(len(a))[:, None]
    left = a[row, 0, seq // 5]
    right = a[row, 1, seq % 5]
    left /= left.sum(-1, keepdims=True)
    right /= right.sum(-1, keepdims=True)
    base = left[..., None] * right[..., None, :]
    corr = cross[row, seq]
    table = base.copy()
    table[:, :, 1:, 1:] *= np.exp(corr.clip(-4, 4))
    for step in range(128):
        table *= (left / table.sum(3).clip(1e-30))[..., None]
        table *= (right / table.sum(2).clip(1e-30))[..., None, :]
        if step in (7, 15, 31, 63) and np.max(abs(table.sum(3) - left)) < 1e-8:
            break
    np.testing.assert_allclose(table.sum(3), left, atol=1e-7)
    np.testing.assert_allclose(table.sum(2), right, atol=1e-7)
    return table, base


def combine(p):
    out = np.zeros((len(p), 6, 6))
    out[:, 0, 0] = 1.0
    transition = TRANSITION.reshape(24, 6)
    for j in range(5):
        add = np.einsum("nij,nab->niajb", out, p[:, j], order="C").reshape(-1, 24, 24)
        out = transition.T @ (add @ transition)
    out = out.reshape(-1, 36)
    np.testing.assert_allclose(out.sum(1), 1.0, atol=2e-6)
    return out


def models(tempo, raw):
    a, mutual, naive, hit = projected(tempo)
    seq = order(mutual)
    prob, strength = adjustments(tempo)
    prob = {k: prob[k] for k in ("product", "corrected")}
    associations = {k: v[:, 160:].reshape(-1, 25, 3, 3) for k, v in raw.items()}
    for k, v in associations.items():
        if k == "product":
            continue
        table, base = match(a, seq, v)
        prob[k] = combine(table)
        if k == "context":
            np.testing.assert_allclose(combine(base), prob["product"], atol=2e-6)
            table[:, 1:] = base[:, 1:]
            prob["first_pair"] = combine(table)
            for name, rank in (("naive", naive), ("contact", hit)):
                prob[name] = combine(match(a, order(rank), v)[0])
            # Rotate the counterpart along the same recipient's row.
            shifted = np.roll(v.reshape(-1, 5, 5, 3, 3), 1, 2).reshape(v.shape)
            prob["shift"] = combine(match(a, seq, shifted)[0])
    for law in prob.values():
        for axis in (1, 2):
            np.testing.assert_allclose(
                law.reshape(-1, 6, 6).sum(axis), prob["product"].reshape(-1, 6, 6).sum(axis), atol=3e-6
            )
    return prob, strength


def main():
    z = read()
    y, t, _ = injury(z)
    idx, _, _, _ = label(z, y, t)
    m = z["dt"] == 16
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    here = dict(r=z["r"][m])
    allrows = np.ones(m.sum(), bool)
    truth = team(np.eye(36)[idx[m]])
    rows = []
    for s in ("strict", "teams", "maps"):
        tempo = selected(TEMPO, z, s, m, ["tempo"])["tempo"]
        raw = selected(FILE, z, s, m, MAIN + TEST)
        players = {k: person(v[:, :160].reshape(-1, 10, 16)) for k, v in raw.items()}
        players["tempo"] = person(tempo)
        for task, b in person(y[m]).items():
            assess_one(
                rows, here, fr, s, allrows, "player", task, b, {k: p[task] for k, p in players.items()}, "context"
            )
        old = selected(PRICE, z, s, m, ("rates", "ferberite", "state"))
        prob, strength = models(tempo, raw)
        pred = {k: team(v) for k, v in prob.items()}
        win = {k: (v * old["rates"]).sum(1) for k, v in prob.items()}
        win.update(state=old["state"], ferberite=old["ferberite"])
        for tag, ok in (("all", allrows), ("high", strength >= 0.02)):
            for task, b in truth.items():
                assess_one(rows, here, fr, s, ok, tag, task, b, {k: p[task] for k, p in pred.items()}, "context")
            assess_one(rows, here, fr, s, ok, tag, "win", z["win"][m], win, "context")
            print(
                s,
                tag,
                ok.sum(),
                {
                    k: round(float(((v[ok] - truth["joint"][ok]) ** 2).sum(1).mean()), 6)
                    for k, v in prob.items()
                    if k in ("corrected", "product", "context", "constant", "binary", "shift")
                },
                flush=True,
            )
    pd.DataFrame(rows).to_csv(OUT / "lepidocrocitescore.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
