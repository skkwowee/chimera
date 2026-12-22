"""Smithsonite. Estimate T win given damage or a kill and trade.

Use the same +2 s population and held splits as Phosgenite Value.
Fit one price per hypothetical first gun killer, victim and trade
state plus no unique gun kill. Also condition on the side suffering
first damage and whether the victim died immediately. Integrate
these prices over held GPU forecasts in Score. A separate direct
control adds projected angles, including the force of second lines,
to present pressure. Development only.
"""

import numpy as np
from phosgenitevalue16 import (
    GPU,
    complete,
    cues,
    degrees,
    dot,
    economy,
    expit,
    force,
    gather,
    groups,
    intervention,
    logistic,
    match,
    standard,
)
from smithsonitebank16 import OUT, REV, A, B, development, read

FILE = OUT / "smithsoniteprice-branches-local.npz"


def sample():
    z = read()
    h = z["age"] == 128
    return {k: v[h] for k, v in z.items()}


def screen(z):
    return ~z["seen"].any((1, 2, 3))


def cross(z, body, k):
    x = z["x"][:, 0]
    aim = np.exp(-degrees(x)[:, A, B] / 14)
    ready = (x[:, A, 8] > 0) & (x[:, A, 9] == 0) & (x[:, A, 14] == 0)
    fan = (z["fan_a"] | z["fan_b"]) * 0.25
    if k == "fan":
        reach = fan
    elif k == "path":
        reach = np.maximum.reduce(
            [fan, 1.0 * z["front"], 0.9 * z["short"], 0.65 * z["long"], 0.75 * z["victim"], 0.75 * z["shooter"]]
        )
    else:
        reach = np.maximum(fan, z[k])
    lane = (0.25 + 0.75 * aim) * reach * (0.2 + 0.8 * ready)
    charge = (lane * (1 - 0.7 * lane[:, REV])).reshape(-1, 2, 5, 5)
    # For each potential victim combine its strongest two incoming lines.
    risk = np.sort(charge, axis=2)[:, ::-1, -2:, :].transpose(0, 2, 1, 3).reshape(-1, 2, 10)
    close = np.exp(-z["dist"][:, 0].min(1) / 650)
    exposure = risk[:, 1] * body
    return np.c_[dot(exposure), dot(exposure * close), dot(risk[:, 0] * body)]


def fit(z, cv, x, extra, effects, ev, first):
    n = len(x)
    y = z["win"]
    struck = np.stack([z["nonfatal"], z["fatal"]], -1).reshape(n, 2, 5, 2).sum(2).reshape(n, 4)
    out = dict(kill=np.zeros((n, 101)), hit=np.zeros((n, 5)), direct=np.zeros(n))
    for k in extra:
        out[k] = np.zeros(n)
    for a, b in zip(*cv, strict=True):
        g = standard(x, a)
        u = g[a]
        v = g[b]
        win = y[a]
        for k, score in extra.items():
            d = standard(score, a)[:, 1:] * 0.55
            out[k][b] = np.c_[v, d[b]] @ logistic(np.c_[u, d[a]], win, penalty=125)
        out["direct"][b] = v @ logistic(u, win, penalty=125)
        beta = logistic(np.c_[u, 3 * struck[a]], win, penalty=125)
        out["hit"][b] = (v @ beta[:-4])[:, None] + np.r_[3 * beta[-4:], 0]
        parameter = logistic(np.c_[u, effects[np.flatnonzero(a), ev[a]]], win, penalty=125)
        out["kill"][b] = (v @ parameter[:-11])[:, None] + effects[b] @ parameter[-11:]
    result = {k: expit(v) for k, v in out.items()}
    result["previous"] = (result["kill"] * complete(first)).sum(1)
    return result


def main():
    d = development()[0]
    z = sample()
    body, danger = force(z, cues(z), "full")
    x = np.column_stack(economy(z, body, danger))
    extra = {k: cross(z, body, k) for k in ("path", "fan", "front", "reverse", "shift")}
    effects = intervention(z, body, danger)
    ev = match(z)
    save = {k: z[k] for k in ("r", "tick")}
    for s, cv in groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])):
        first = gather(GPU, z, s)["direct_edges"]
        result = fit(z, cv, x, extra, effects, ev, first)
        print(s, {k: round(((v - z["win"]) ** 2).mean(), 7) for k, v in result.items() if v.ndim == 1}, flush=True)
        save.update({s + "_" + k: v for k, v in result.items()})
    with np.load(OUT / "phosgenitebridge-review-local.npz") as f:
        for k in ("r", "tick"):
            np.testing.assert_array_equal(save[k], f[k])
        np.testing.assert_allclose(save["strict_previous"], f["named"], atol=1.0e-8)
    np.savez_compressed(FILE, **save)


if __name__ == "__main__":
    main()
