"""Does a player's earlier-round record transfer to current fights?

Evaluate all clocks with held predictions. For player Brier scores
average over currently living players per clock. Require known site
state for site and actor scores. Chain marginalizes over 29 fight
and seven site outcomes. Priced replaces the fight distribution with
Birch's held forecast. Earlier rounds never supply fitted forecasts.
Positive gain favors the second model. Series intervals hold forecasts
fixed. All comparisons exploratory on development panels.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from lindennet16 import MAIN, SPLITS, TEST, path
from pinescore16 import loss
from reednet16 import inputs
from shoalscore16 import checks
from tarnscore16 import score29


def report(rows, z, a, d, s):
    ix = z[s + "_test"].any(0)
    r = z["r"][ix]
    f = d.iloc[r].reset_index(drop=True)
    rd = f["round"].to_numpy()
    live = z["live"][ix]
    mask = z["known"][ix]
    all_ = r >= 0
    goal = np.eye(6)[z["target"][ix]]
    code = np.eye(29)[z["code"][ix]]
    site = np.eye(7)[z["site"][ix]]
    actor = a["aux"][ix]
    with np.load(OUT / f"birchscore-{s}-local.npz") as b:
        np.testing.assert_array_equal(b["r"], r)
        best = b["half"]
    value = {}
    fight = {"birch": score29(best, code)}
    people = {}
    for k in MAIN + (TEST if s == "strict" else ()):
        with np.load(path(s, k)) as h:
            np.testing.assert_array_equal(h["r"], r)
            p = {j: h[j].astype(float) for j in h.files if j != "r"}
        value[k] = loss(p["direct"], goal)
        if k.startswith("pure"):
            continue
        fight[k] = score29(p["fight"], code)
        value[k + "_chain"] = loss(p["chain"].sum(1), goal)
        value[k + "_priced"] = loss((best[:, :, None] * p["byfight"]).sum(1), goal)
        costs = ((p["actor"] - actor) ** 2).sum(1) / live.sum(1)[:, None]
        people[k] = dict(
            zip(["near", "death", "sustained", "gap", "dealt", "taken", "opener", "traded"], costs.T, strict=True)
        )
        people[k]["site"] = ((site - p["site"]) ** 2).sum(1)
    core = [("blank", "player"), ("team", "player")]
    control = [(k, "player") for k in TEST if not k.startswith("pure")] if s == "strict" else []
    pure = (
        [("pure_blank", "pure"), ("pure", "player"), ("pure", "player_chain"), ("pure", "player_priced")]
        if s == "strict"
        else []
    )
    chain = [
        ("player", "player_chain"),
        ("player", "player_priced"),
        ("blank_chain", "player_chain"),
        ("team_chain", "player_chain"),
    ]
    checks(rows, s, f, "fight", fight, core + control + [("birch", "player")], all_, "clock")
    checks(rows, s, f, "players", people, core + control, mask, "clock")
    for policy in ("clock", "review"):
        checks(rows, s, f, "value", value, core + control + pure + chain, all_, policy)
    for name, use in [
        ("first", rd == 1),
        ("same_half", (rd >= 2) & (rd <= 12)),
        ("switch", (rd >= 13) & (rd <= 24)),
        ("early", f.seconds.to_numpy() == 10),
    ]:
        checks(rows, s, f, name, value, core + control, use, "clock")
    print(s, flush=True)


if __name__ == "__main__":
    z, a = inputs()
    d = development()[0]
    rows = []
    for s in SPLITS:
        report(rows, z, a, d, s)
    pd.DataFrame(rows).to_csv(OUT / "lindenscore.csv", index=False, float_format="%.10f")
