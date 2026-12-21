"""Distance competition, coverage, replacement identity and value.

All tests are fixed forecasts on development observations. Positive
gain favors the second forecast. Four missing future spatial labels
are excluded only from the location tasks. Joint, replacement and
position scores include the mass on no relevant player. In the given
diagnostic, compare the conditional identity only after learning that
an actual replacement happened. These hindsight labels never enter
the spectator probabilities. Uncertainty resamples whole series and
omits all cost of selecting methods during development.
"""

import numpy as np
import pandas as pd
import torch
from aspennet16 import MAIN, SPLITS, TEST, contest, integration, labels, path
from cedargrid16 import FILE
from cedarnet16 import path as prior
from cedarscore16 import site
from history16 import OUT, development
from oaknet16 import read
from pinescore16 import loss
from shoalscore16 import checks
from tarnscore16 import score29


def audit():
    # Enumerate every possible distance assignment including absence.
    # Uniform within-bin rank splits the nearest win evenly among ties.
    state = np.indices((6,) * 5).reshape(5, -1).T
    rng = np.random.default_rng(61)
    weight, beyond = map(torch.from_numpy, integration())
    for n in range(1, 6):
        for old in range(n):
            live = np.arange(5) < n
            anchor = np.arange(5) == old
            p = rng.dirichlet([0.65] * 6, 5)
            p[~live] = np.eye(6)[5]
            prob = p[np.arange(5), state].prod(1)
            winner = (state == state.min(1, keepdims=True)) & (state < 4)
            win = winner / winner.sum(1, keepdims=True).clip(min=1)
            alive = state[:, old] != 5
            no = ~winner.any(1)
            sub = (prob[:, None] * win).T @ np.stack([alive, ~alive], 1)
            sub[old] = 0
            ref = [prob @ win[:, old], sub[:, 0].sum(), prob @ (no & alive), sub[:, 1].sum(), prob @ (no & ~alive)]
            v = torch.tensor(p, dtype=torch.float32, requires_grad=True)
            status, who = contest(
                v[None, None],
                torch.tensor(anchor[None, None]),
                torch.tensor(live[None, None], dtype=torch.float32),
                weight,
                beyond,
            )
            np.testing.assert_allclose(status.detach()[0, 0], ref, atol=1e-6)
            np.testing.assert_allclose(who.detach()[0, 0], sub.T, atol=1e-6)
            (status.square().sum() + who.square().sum()).backward()
            assert torch.isfinite(v.grad).all()
    print("Verified 15 rosters × 7776 assignments", flush=True)


def details(p, y, slot):
    scores = site(p, y, slot)
    q = p["who"][:, 1]
    diff = q - np.eye(6)[slot, :5] * (y == 3)[:, None]
    scores["identity_after_death"] = (diff**2).sum(1) + diff.sum(1) ** 2
    return scores


def given(p, slot):
    q = p["who"].sum(1)
    v = q / q.sum(1, keepdims=True).clip(min=1e-10)
    return dict(role=((v - np.eye(6)[slot, :5]) ** 2).sum(1), miss=(v.argmax(1) != slot).astype(float))


def run(rows, s, d, z, c, band):
    ix = z[s + "_test"].any(0)
    r = z["r"][ix]
    frame = d.iloc[r].reset_index(drop=True)
    np.testing.assert_array_equal(r, c["r"][ix])
    mask = z["known"][ix]
    y = c["state"][ix]
    slot = c["slot"][ix]
    near = c["near"][ix]
    live = z["live"][ix, 5:]
    present = z["aux"][ix, 5:, 0]
    full = r >= 0
    truth = np.eye(6)[z["target"][ix]]
    seq = np.eye(29)[z["code"][ix]]
    occ = np.eye(6)[band[ix]]
    keys = ("cedar",) + MAIN + (TEST if s == "strict" else ())
    prob = {}
    result = {}
    fight = {}
    bands = {}
    reach = {}
    with np.load(OUT / f"birchscore-{s}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        best = f["half"]
    for key in keys:
        with np.load(prior(s, "link") if key == "cedar" else path(s, key)) as f:
            np.testing.assert_array_equal(f["r"], r)
            p = {k: f[k].astype(float) for k in f.files if k != "r"}
        result[key] = loss(p["direct"], truth)
        prob[key] = {k: p[k] for k in ("state", "spots", "who")}
        reach[key] = p["actor"][:, 5:, 0]
        if "band" in p:
            e = p["band"] - occ

            def avg(v, live=live):
                return (v * live).sum(1) / live.sum(1)

            bands[key] = dict(
                distance=avg((e**2).sum(2)), close=avg(e[:, :, :4].sum(2) ** 2), death=avg(e[:, :, 5] ** 2)
            )
            reach[key + "_band"] = p["state"][:, :5].sum(1, keepdims=True) * p["band"][:, :, :4].sum(2) * live
        if key in ("race", "graph", "cedar"):
            fight[key] = score29(p["fight"], seq)
            priced = (best[:, :, None] * p["byfight"]).sum(1)
            result[key + "_chain"] = loss(p["chain"], truth)
            result[key + "_priced"] = loss(priced, truth)
    prob["mix"] = {k: np.mean([prob[a][k] for a in ("direct", "race")], 0) for k in prob["race"]}
    bank = {k: details(p, y, slot) for k, p in prob.items()}
    role = {k: given(p, slot) for k, p in prob.items()}
    core = [
        ("cedar", "direct"),
        ("cedar", "race"),
        ("cedar", "graph"),
        ("graph", "race"),
        ("direct", "race"),
        ("direct", "mix"),
        ("cedar", "mix"),
    ]
    extra = [(k, "race") for k in TEST] if s == "strict" else []
    checks(rows, s, frame, "site", bank, core + extra, mask, "clock")
    checks(rows, s, frame, "near", bank, core, mask & near, "clock")
    checks(rows, s, frame, "outside", bank, core, mask & ~near, "clock")
    for name, sel in [("given", np.isin(y, [1, 3])), ("given_dead", y == 3)]:
        checks(rows, s, frame, name, role, core, sel & mask, "clock")
    checks(rows, s, frame, "band", bands, [("direct", "race")] + extra, mask & (y < 5), "clock")
    checks(rows, s, frame, "fight", fight, [("cedar", "graph"), ("cedar", "race"), ("graph", "race")], full, "clock")
    with np.load(OUT / f"wakesite-{s}-readout-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        reach["wake"] = f["fate"][:, 5:, 3]
    with np.load(OUT / f"cedarroute-{s}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        reach["old"] = f["half"][:, 5:]
    reach["pair"] = 0.5 * (reach["direct_band"] + reach["wake"])
    reach["mix"] = 0.5 * (reach["direct_band"] + reach["old"])
    cover = {
        k: dict(near=((q - present) ** 2).sum(1) / live.sum(1), count=(q - present).sum(1) ** 2)
        for k, q in reach.items()
    }
    checks(
        rows,
        s,
        frame,
        "actor",
        cover,
        [("old", k) for k in ("direct", "direct_band", "race_band", "graph", "pair", "mix")]
        + [("direct", "direct_band"), ("race", "race_band"), ("wake", "pair")],
        mask,
        "clock",
    )
    pairs = [("direct", "race"), ("graph", "race"), ("cedar", "race"), ("cedar", "direct")]
    for k in ("race", "graph"):
        pairs.extend([(k, k + "_chain"), (k, k + "_priced"), (k + "_chain", k + "_priced"), ("direct", k + "_priced")])
    for policy in ("clock", "review"):
        checks(rows, s, frame, "value", result, pairs, full, policy)
    b = prob["mix"]
    for name, v, t in [
        ("replacement", b["state"][:, [1, 3]].sum(1), np.isin(y, [1, 3])),
        ("after_death", b["state"][:, 3], y == 3),
    ]:
        for cut in (0, 0.05, 0.10, 0.20, 0.40, 0.60):
            sel = mask & (v >= cut)
            if not sel.any():
                continue
            rows.append(
                dict(
                    split=s,
                    policy="clock",
                    scope="calibration",
                    task=name,
                    model="mix",
                    n=sel.sum(),
                    threshold=cut,
                    forecast=v[sel].mean(),
                    observed=t[sel].mean(),
                    correct=t[sel].sum(),
                )
            )
    print(s, flush=True)


if __name__ == "__main__":
    audit()
    d = development()[0]
    z = read()
    rows = []
    with np.load(FILE) as f:
        c = {k: f[k] for k in ("r", "state", "slot", "near")}
    band = labels(z, c)
    for s in SPLITS:
        run(rows, s, d, z, c, band)
    pd.DataFrame(rows).to_csv(OUT / "aspenscore.csv", index=False, float_format="%.10f")
