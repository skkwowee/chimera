"""Which movements and sightline probes predict C4 access?

Direct nested probabilities for plant, guarded approach, open approach
or none at the same regular pauses. Ablations refit the full pipeline.
The only future information is in the training labels and evaluation.
"""

import numpy as np
import pandas as pd
from breachfield16 import fields
from breachflow16 import assessment, fit
from breachgrid16 import grid
from history16 import OUT, development, load_forecasts
from volleyfirst16 import folds


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    f = fields()
    g = grid()
    r = g["r"]
    np.testing.assert_array_equal(f["r"], r)
    y = g["state"]
    route = np.c_[f["state"], f["route"]]
    move = np.c_[route, f["velocity"]]
    face = np.c_[move, f["face"]]
    design = dict(
        base=f["state"],
        route=route,
        move=move,
        face=face,
        full=np.c_[face, f["lane"]],
        old=np.c_[move, f["old"]],
        peer=np.c_[move, f["peer"]],
        back=np.c_[face, f["back"]],
        wrong=np.c_[face, f["wrong"]],
    )
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        use, groups = folds(d, r, n, split)
        keys = list(design) if split == "strict" else ["route", "move", "face", "full"]
        bank = {k: np.zeros((use.sum(), 4)) for k in keys}
        for it, (a, b) in enumerate(groups):
            for key in keys:
                bank[key][b[use]] = fit(design[key], y, a, b, None)[:, 0]
            if it % 20 == 0:
                print(split, it, flush=True)
        for v in bank.values():
            np.testing.assert_allclose(v.sum(1), 1)
        np.savez(OUT / f"breachroute-{split}-local.npz", r=r[use], **bank)
        pairs = [("full", "route"), ("move", "route"), ("face", "move"), ("full", "face")]
        if split == "strict":
            pairs.extend([("route", "base"), ("face", "old"), ("face", "peer"), ("full", "back"), ("full", "wrong")])
        for scope, mask in {"all": use, "away": use & ~g["already"], "near": use & g["already"]}.items():
            rows.extend(
                assessment(d, r[mask], y[mask], {key: q[mask[use]] for key, q in bank.items()}, split, pairs, scope)
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "breachroute.csv", index=False)
    print(df.query("split=='strict' and scope=='all' and task=='state'").iloc[:, :9].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
