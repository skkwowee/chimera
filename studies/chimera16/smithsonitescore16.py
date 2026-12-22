"""Smithsonite. All tests at +2 s, development only.

Compare the full projected first damage pair law to a matched
unprojected model. Also score recipients, shooter, contact timing,
actual open lines, first kill and trades, and round conversion at
fixed prices. Restrict each slice before selecting first clocks.
Use equal clock weights and paired series resampling with fixed fits.
All contrasts except the hidden pair comparison are exploratory.
"""

import numpy as np
import pandas as pd
from orpimentscore16 import assess
from smithsonitebank16 import REV
from smithsonitefire16 import FILE as FIRE
from smithsoniteprice16 import FILE as PRICE
from smithsoniteprice16 import GPU, OUT, A, B, complete, development, gather, sample, screen

FILE = OUT / "smithsonitescore-review-local.npz"


def roles(a, src=False):
    return np.stack([a[:, (A if src else B) == j].sum(1) for j in range(10)], 1)


def subset(rows, z, frame, s, mask, tag, task, actual, pred, main):
    assess(
        rows,
        dict(r=z["r"][mask]),
        frame.iloc[mask],
        s,
        tag + "_" + task,
        actual[mask],
        {k: v[mask] for k, v in pred.items()},
        main,
    )


def legal(z, v):
    size = z["live"].reshape(-1, 2, 5).sum(2)
    ok = size[:, B // 5] > 1
    u = v.copy()
    u[:, :, 1] *= ok
    u[:, :, 0] += v[:, :, 1] * ~ok
    return u


def prices(z, p, death, q):
    w = {"old": p["previous"], "now": p["direct"]}
    for k in ("fan", "path", "front", "reverse", "shift"):
        w["pressure_" + k] = p[k]
    for k, v in death.items():
        w[k] = (complete(v) * p["kill"]).sum(1)
    np.testing.assert_allclose(w["old"], w["previous"], atol=2.0e-7)
    for k, v in q.items():
        if v.shape[2] < 10:
            continue
        fatal = roles(v[:, :, 9])
        struck = roles(v[:, :, 0])
        side = np.stack([struck - fatal, fatal], 2).reshape(-1, 2, 5, 2).sum(2)
        w["damage_" + k] = (complete(side) * p["hit"]).sum(1)
    return w


def main():
    z = sample()
    frame = development()[0].iloc[z["r"]]
    hidden = screen(z)
    quiet = hidden & ~(z["activity"][:, :, 0] < 32).any(1)
    all_rows = np.ones(len(hidden), bool)
    even = np.diff(z["live"].reshape(-1, 2, 5).sum(2), axis=1)[:, 0] == 0
    pair = z["edge"]
    lethal = (z["src"][:, None] == A) & (z["dst"][:, None] == B)
    truth = lethal[:, :, None] & (z["trade"][:, None, None] == np.arange(2))
    rows = []
    for s in ("strict", "teams", "maps"):
        q = gather(FIRE, z, s)
        prev = gather(GPU, z, s)["direct_edges"]
        p = gather(PRICE, z, s)
        hit = {k: v[:, :, 0] for k, v in q.items()}
        death = {"previous": prev}
        for k, v in q.items():
            if v.shape[2] > 1:
                death[k + "_direct"] = v[:, :, 1:3]
            if v.shape[2] > 3:
                death[k + "_stage"] = v[:, :, 3:5]
        death["path_mix"] = (death["path_direct"] + death["path_stage"]) / 2
        death["blend"] = legal(z, (death["path_mix"] + prev) / 2)
        w = prices(z, p, death, q)
        print(s, "win", [(k, round(((v - z["win"]) ** 2).mean(), 7)) for k, v in w.items()], flush=True)
        for tag, mask in [
            ("hidden", hidden),
            ("all", all_rows),
            ("quiet", quiet),
            ("visible", ~hidden),
            ("level", hidden & even),
        ]:

            def score(task, y, v, models, tag=tag, mask=mask, s=s):
                subset(rows, z, frame, s, mask, tag, task, y, v, models)

            score("pair", complete(pair), {k: complete(v) for k, v in hit.items()}, ["full", "path"])
            score("win", z["win"], w, ["blend"])
            if tag in ("level", "quiet", "visible"):
                continue
            for task, a in [("source", True), ("target", False)]:
                score(task, complete(roles(pair, a)), {k: complete(roles(v, a)) for k, v in hit.items()}, ["path"])
            score("event", pair.sum(1), {k: v.sum(1) for k, v in hit.items()}, ["path"])
            score(
                "victim",
                complete(z["death"]),
                {k: complete(roles(v.sum(2))) for k, v in death.items()},
                ["path_stage", "blend"],
            )
            score("exchange", complete(truth), {k: complete(v) for k, v in death.items()}, ["path_stage", "blend"])
            score("trade", z["trade"], {k: v[:, :, 1].sum(1) for k, v in death.items()}, ["blend"])
            if s != "strict":
                continue
            extra = {k: v for k, v in q.items() if v.shape[2] == 12}
            for j in (0, 1):
                score("line" + str(j), z["views"][:, :, j], {k: v[:, :, 5 + j] for k, v in extra.items()}, ["path"])
                score(
                    "early" + str(j),
                    complete(pair * (z["lead"][:, None] <= 32 * (j + 1))),
                    {k: complete(v[:, :, 7 : 8 + j].sum(2)) for k, v in extra.items()},
                    ["path"],
                )
            score("same", complete(pair * lethal), {k: complete(v[:, :, 10]) for k, v in extra.items()}, ["path"])
            score(
                "return",
                complete(pair * lethal[:, REV]),
                {k: complete(v[:, :, 11]) for k, v in extra.items()},
                ["path"],
            )
        if s == "strict":
            np.savez_compressed(
                FILE,
                r=z["r"],
                tick=z["tick"],
                path=q["path"],
                raw=hit["raw"],
                kill=death["blend"],
                old=w["previous"],
                win=w["blend"],
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "smithsonitescore.csv", index=False, float_format="%.9f")
    print(df.query("split=='strict' and scope=='all' and task=='hidden_pair' and ref=='raw'").to_string(index=False))


if __name__ == "__main__":
    main()
