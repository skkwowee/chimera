"""Test hypothetical death branches against local corrections and unchanged reads."""

import numpy as np
import pandas as pd
from crocoiteeuclasejoltwin16 import V
from crocoiteeuclaseknellscore16 import jolt, load_data, losses, score, truth, units
from crocoiteeuclaseknellscore16 import store as knell
from crocoiteeuclaselumencap16 import OUT, SPLITS, data, load, store


def main():
    b, d, v = data()
    _, z, _, _ = load()
    f, _ = load_data()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    with np.load(store("tree")) as a:
        q, i, g, h = a["q"], a["i"], a["g"], a["h"]
    l = np.arange(len(q))
    ok = f["keep"][q]
    groups = units(dict(r=ids), r[q], dict(contact=ok))
    allreads = units(dict(r=ids), r, dict(all=f["keep"]))
    y = truth(f)[q]
    death = (f["y"][q].astype(float) + f["follow"][q]) @ np.eye(10)[V]
    rows = []
    with (
        np.load(store("tilt")) as net,
        np.load(knell("price")) as price,
        np.load(jolt("roll")) as old,
        np.load(knell("risk")) as prior,
        np.load(store("net")) as fresh,
    ):
        for split in SPLITS:
            k = split + "_"
            joint = price[k + "joint"]
            base = (joint * old[k + "guard_roundHalf_law"]).sum(1)
            vals = {}
            costs = {}
            for key in net:
                if not key.startswith(k) or not key.endswith("_law"):
                    continue
                tag = key[len(k) : -4]
                a = net[key[:-3] + "first"]
                c = net[key[:-3] + "second"]
                law = net[key]
                risk = (a + c) @ np.eye(10)[V]
                if tag == "base":
                    np.testing.assert_allclose(law, old[k + "guard_roundHalf_law"][q], atol=1e-8)
                    ref = risk
                pred = base.copy()
                pred[q] = (law * joint[q]).sum(1)
                costs[tag] = losses(b["win"], pred)
                loss = (risk - death) ** 2
                vals[tag] = np.c_[
                    ((law - y) ** 2).sum(1),
                    ((law - y)[:, [3, 7]].sum(1)) ** 2,
                    loss[l, h],
                    loss[l, g],
                    loss.sum(1),
                    costs[tag][q],
                ]
            for name, p in (("knell", prior[k + "visible100"][i, 1:3]), ("shift", fresh[k + "aim"][i, 3:5])):
                scale = 0.5 * (joint[q, 2] - joint[q, 1])
                change = 0.5 * np.where(g < 5, 1.0, -1.0) * scale * (p[:, 0] - p[:, 1] - ref[l, h] + ref[l, g])
                pred = base.copy()
                pred[q] = (base[q] + change).clip(1e-5, 1 - 1e-5)
                costs[name] = losses(b["win"], pred)
                vals[name] = vals["base"].copy()
                vals[name][:, -2:] = costs[name][q]
            for refname in ("base", "aim", "knell"):
                score(
                    rows,
                    d,
                    groups,
                    split,
                    "path",
                    vals,
                    ["law", "reply", "victim", "shooter", "allDeath", "win", "log"],
                    refname,
                )
                score(rows, d, allreads, split, "value", costs, ["win", "log"], refname)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaselumenbridge.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
