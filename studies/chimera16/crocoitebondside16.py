"""Test whether separating repeat kills and returns helps prediction
of which side loses the next player. Use identical inputs in both arms."""

import numpy as np
import pandas as pd
from crocoitebondrace16 import OUT, clocks, development, features, g, predict, sample, score, target
from crocoitefeedprice16 import context, integrate


def main():
    d = development()[0]
    z = sample()
    s, label, _ = target(z)
    _, pressure, sign = context(z, d, 0, s)
    win = d.win.to_numpy()[z["r"][s]].astype(float)
    plan = clocks(z, s)
    make = features(z, s)
    code = np.array([0, 1, -1, 1, -1, 0])
    signed = (1 + code[label] * sign).astype(int)
    own = 1 + code[label]
    hit = np.eye(3)[own]
    rows = []
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        cv = tr[:, s], te[:, s]
        direct, table = integrate(pressure, win, cv, signed, 3)
        table = np.where(sign[:, None] > 0, table, table[:, ::-1])
        x = make("full")
        race = predict(x, np.eye(6)[label], cv) @ np.eye(3)[1 + code]
        grouped = predict(x, hit, cv)
        coarse = predict(make("static"), hit, cv)
        cues = predict(make("mute"), hit, cv)
        board = predict(pressure, hit, cv)
        models = dict(race=race, group=grouped, static=coarse, mute=cues, board=board, blend=(race + grouped) / 2)
        score(
            rows,
            d,
            plan,
            split,
            "side",
            {k: ((v - hit) ** 2).sum(1, keepdims=True) for k, v in models.items()},
            ["brier"],
            "race",
        )
        odds = {k: (v * table).sum(1) for k, v in models.items()}
        odds["direct"] = direct
        score(rows, d, plan, split, "price", {k: ((v - win) ** 2)[:, None] for k, v in odds.items()}, ["win"], "race")
        print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "crocoitebondside.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
