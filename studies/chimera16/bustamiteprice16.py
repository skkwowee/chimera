"""Bustamite. Does pricing the entire roster help predict who wins?

Marginal forecasts for each living player are integrated independently
to form the distribution of the casualty difference for the shooter's
team. Use the training outcomes to estimate a conditional win curve
at each hypothetical difference. This approximation permits impossible
joint events. The observed difference never enters held prediction.
Compare with pricing just the shooter vs opponents and with the direct
win models. The live-player Brier is averaged within each reading.
Series intervals keep predictions fixed. Development only.
"""

import numpy as np
import pandas as pd
from bustamitefield16 import FILE
from bustamitenet16 import FILE as FOCAL
from bustamitescore16 import link
from johannsenitenet16 import development, e, g, m
from johannsenitescore16 import price


def law(p, ally):
    # Index equals enemy deaths plus allied survivors. Subtract five
    # for casualty margin, padding dead allies as no additional death.
    rates = np.where(ally, 1 - p, p)
    mass = np.ones((len(p), 1))
    for v in rates.T:
        mass = np.pad(mass * (1 - v[:, None]), ((0, 0), (0, 1))) + np.pad(mass * v[:, None], ((0, 0), (1, 0)))
    np.testing.assert_allclose(mass.sum(1), 1, atol=1e-6)
    return mass


def estimate(z, cv, margin):
    out = np.empty((len(margin), 11))
    core = np.c_[z["core"], z["margin"]]
    for tr, te in zip(*cv, strict=True):
        x, st = m.transform(core, tr)
        b = m.logistic(np.c_[x, 4 * margin[tr]], z["win"][tr].astype(float), penalty=120)
        out[te] = m.expit((st(core[te]) @ b[:-1])[:, None] + 4 * b[-1] * np.arange(-5, 6))
    return out


def panels(z, meta, split, cv, net, rows):
    n = len(meta)
    ally = np.arange(10) // 5 == z["u"][:, None] // 5
    actor = np.arange(10) == z["u"][:, None]
    live = z["live"]
    masks = dict(all=live, actor=actor, mates=live & ally & ~actor, rivals=live & ~ally)
    y = z["labels"].astype(float)
    delta = ((1 - 2 * ally.astype(int)) * y[:, :, 3]).sum(1).astype(int)
    target = np.eye(11)[5 + delta]
    cost = estimate(z, cv, delta)
    linear, duel = price(dict(z, core=np.c_[z["core"], z["margin"]]), cv)
    arms = {k.split("_")[1]: v for k, v in z.items() if k.startswith(split + "_")}
    scores = {}
    outputs = {}
    names = []
    for key, v in arms.items():
        if key == "direct":
            continue
        pred = v[:, :40].reshape(n, 10, 4).astype(float)
        assert pred[~live].max() < 1e-6
        mass = law(pred[:, :, 3], ally)
        win = (mass * cost).sum(1)
        outputs[key] = win
        losses = []
        names = []
        for tag, mask in masks.items():
            err = (((pred - y) ** 2) * mask[:, :, None]).sum(1) / mask.sum(1, keepdims=True).clip(1)
            # No live teammate gives zero loss in both arms.
            losses.append(err)
            names.extend([tag + "_" + k for k in ("hit16", "hit64", "death16", "death64")])
        scores[key] = np.column_stack([*losses, ((mass - target) ** 2).sum(1), (win - z["win"]) ** 2])
    names += ["balance", "linked"]
    outputs["direct"] = arms["direct"]
    outputs["joint"] = arms["stride"][:, -1]
    outputs["linear"] = linear
    outputs["focal"] = link(net[split + "_track"], duel)
    outputs["original"] = (net[split + "_real"] + outputs["focal"]) / 2
    outputs["full"] = (net[split + "_real"] + outputs["stride"]) / 2
    outputs["both"] = (outputs["stride"] + outputs["focal"]) / 2
    outputs["ensemble"] = (net[split + "_real"] + net[split + "_replicate"]) / 2
    for scope, i in (
        ("all", np.arange(n)),
        ("first", e.first_crossing(z, np.ones(n), 0)),
        ("after", np.flatnonzero(z["first"])),
    ):
        for a in ("current", "reverse"):
            if a not in scores:
                continue
            g.summarize(
                rows, meta.iloc[i], "brier", split, scope, a + "_vs_stride", names, scores[a][i], scores["stride"][i]
            )
        for a, b in (
            ("linear", "stride"),
            ("direct", "stride"),
            ("joint", "stride"),
            ("focal", "stride"),
            ("focal", "both"),
            ("ensemble", "full"),
            ("original", "full"),
            ("ensemble", "direct"),
        ):
            errors = [(outputs[k][i, None] - z["win"][i, None]) ** 2 for k in (a, b)]
            g.summarize(rows, meta.iloc[i], "round", split, scope, a + "_vs_" + b, ["win"], *errors)
    return outputs


def main():
    with np.load(FILE) as f:
        z = dict(f)
    with np.load(FOCAL) as f:
        net = dict(f)
    for k in ("r", "t", "u", "win"):
        np.testing.assert_array_equal(z[k], net[k])
    d = development()[0]
    r = z["r"]
    meta = d.iloc[r].reset_index(drop=True)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), r):
        results = panels(z, meta, split, cv, net, rows)
        print(split, {k: round(((p - z["win"]) ** 2).mean().item(), 7) for k, p in results.items()}, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "bustamiteprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
