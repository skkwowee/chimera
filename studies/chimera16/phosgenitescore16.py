"""Phosgenite. Marginalize all hypothetical first victims and killers.

Keep total trading or double probability in each pairing for distance,
rotation and equal-allocation controls. Prefix 'given' is a separate
retrospective score conditional on the actual first pair. All other
scores use every reading, including the no-kill option.
"""

import numpy as np
import pandas as pd
from aragonitefeatures16 import A, B, norm
from aragonitescore16 import complete
from orpimentscore16 import assess, gather
from phosgeniteprice16 import FILE as PRICE
from phosgeniteprice16 import FIRE, FIRST, OUT, development, layout, read, target

FILE = OUT / "phosgenitescore-review-local.npz"


def rules(z, g, prob, first):
    u, e, c = layout(g)
    r = u[:, None]
    ok = z["live"][r, c]
    pose = z["x"][:, 0, :, :3]
    distance = norm(pose[r, c] - pose[r, B[e, None]])
    attack = norm(pose[r, c] - pose[r, A[e, None]])
    outcomes = np.stack([prob[:, :4, :].sum(2), prob[:, :, :4].sum(1)], 2)
    mass = outcomes.sum(1)
    assert outcomes[~ok].max() < 1.0e-6
    seat = np.arange(4)
    peer = np.broadcast_to(seat, c.shape)
    for step in (3, 2, 1):
        other = (seat + step) % 4
        peer = np.where(ok & ok[:, other], other, peer)
    p = first[u, e].sum(1)
    answer = {}
    for k, v in [("equal", ok), ("near", ok * np.exp(-distance / 360)), ("pursue", ok * np.exp(-attack / 360))]:
        w = v / v.sum(1, keepdims=True).clip(1.0e-10)
        answer[k] = w[:, :, None] * mass[:, None]
    answer["rotate"] = outcomes[np.arange(len(c))[:, None], peer]
    result = {}
    for k, v in answer.items():
        np.testing.assert_allclose(v.sum(1), mass, atol=2.0e-6)
        a = np.zeros((len(pose), 10, 2))
        np.add.at(a, (r, c), p[:, None, None] * v)
        result[k] = a.reshape(len(pose), 20)
    return result


def main():
    z, g = read()
    frame = development()[0].iloc[z["r"]]
    rows = []
    h = z["src"] >= 0
    seen = np.where(g["row"][: g["cut"]] >= g["hold"][0])[0]
    np.testing.assert_array_equal(g["row"][seen], g["hold"][h])
    for s in ("strict", "teams", "maps"):
        f = gather(FIRE, z, s)
        a = gather(FIRST, z, s)["direct_edges"]
        pred = {k: v for k, v in f.items() if "_" not in k}
        laws = {k: complete(q[:, 20:]) for k, q in pred.items()}
        assess(rows, z, frame, s, "phase", np.eye(9)[target(z)], laws, ["clock", "direct"])
        players = {k: v[:, :20] for k, v in pred.items()}
        players.update(rules(z, g, f["clock_edge"], a))
        for j, k in enumerate(["back", "second"]):
            actual = z[k][:, None] == np.arange(10)
            actor = {a: v[:, j::2] for a, v in players.items()}
            assess(
                rows, z, frame, s, k, complete(actual), {a: complete(v) for a, v in actor.items()}, ["clock", "direct"]
            )
            binary = {key: v.sum(1) for key, v in actor.items() if key in pred}
            if not j:
                binary["previous"] = a[:, :, 1].sum(1)
            assess(rows, z, frame, s, k + "_any", actual.any(1), binary, ["clock", "direct"])
        given = {k: f[k + "_observed"].reshape(h.sum(), 25) for k in pred}
        assess(
            rows,
            dict(r=z["r"][h]),
            frame.iloc[h],
            s,
            "given_pair",
            np.eye(25)[g["code"][seen]],
            given,
            ["clock", "direct"],
        )
        wins = gather(PRICE, z, s)
        assess(rows, z, frame, s, "win", z["win"], wins, ["identity", "stage_direct"])
        if s == "strict":
            np.savez_compressed(
                FILE,
                r=z["r"],
                tick=z["tick"],
                p=pred["direct"],
                clock=pred["clock"],
                win=wins["identity"],
                previous=wins["previous"],
                first=a,
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "phosgenitescore.csv", index=False, float_format="%.9f")
    print(df.query("scope=='all' and split=='strict' and model=='clock' and ref=='direct'").to_string(index=False))


if __name__ == "__main__":
    main()
