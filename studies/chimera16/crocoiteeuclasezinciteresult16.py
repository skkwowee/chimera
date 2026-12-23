"""Mix hold and continuation for both endpoints. Future frames score only."""

import numpy as np
import pandas as pd
from crocoiteeuclasezincitemotion16 import DATA, FILE, MODES, OUT, SPLITS, load
from crocoiteeuclasezincitesight16 import paircost, score, units
from crocoitefeedscore16 import first


def forecast(v, p, mask):
    i = np.arange(10)[:, None]
    j = 5 * (1 - i // 5) + np.arange(5)
    x = p * mask[:, :, None]
    a = x[:, :, None]
    b = x[:, j]
    return (
        a * b * v["forward"]
        + a * (1 - b) * v["observer"]
        + (1 - a) * b * v["target"]
        + (1 - a) * (1 - b) * v["static"][..., None]
    )


def main():
    b, z, d, _ = load()
    s = b["s"]
    ids, r = np.unique(z["r"][s], return_inverse=True)
    move = np.linalg.norm(z["x"][s, 4, :, :2] - z["x"][s, 1, :, :2], axis=2) >= 10
    move &= b["alive"]
    with np.load(DATA) as f:
        v = dict(f)
    now = v["static"]
    rows = []
    calls = []
    with np.load(FILE) as f:
        for split in SPLITS:
            preds = {mode: f[split + "_" + mode] for mode in MODES}
            preds.update(half=np.full_like(preds["kinetic"], 0.5))
            rays = {k: forecast(v, p, move) for k, p in preds.items()}
            rays.update(forward=v["forward"], hold=np.repeat(now[..., None], 3, axis=3))
            for col, t in enumerate((8, 16, 32)):
                valid = v["valid"][:, :, col]
                truth = v["y"][:, :, col]
                assert np.all(valid <= move)
                count = valid.sum(1).clip(1)
                values = {
                    k: ((((x[:, :, col] - truth) ** 2) * valid).sum(1) / count)[:, None] for k, x in preds.items()
                }
                plan = units(dict(r=ids), r, {"moving": valid.any(1)})
                for ref in ("kinetic", "geometry", "reaction"):
                    score(rows, d, plan, split, "move" + str(t), values, ["continue"], ref)
                eligible = v["eligible"][:, :, :, col]
                labels = v["truth"][:, :, :, col]
                plan = units(dict(r=ids), r, {"all": eligible.any((1, 2))})
                vals = {k: paircost(p[:, :, :, col], labels, eligible) for k, p in rays.items()}
                for ref in ("forward", "half", "geometry"):
                    score(rows, d, plan, split, "view" + str(t), vals, ["view"], ref)
                if t != 16:
                    continue
                # Flag the fastest likely loss of forward progress at the first qualifying kill.
                risk = np.where(move, 1 - preds["geometry"][:, :, col], -1)
                who = risk.argmax(1)
                top = risk.max(1)
                for cut in (0.6, 0.8, 0.9):
                    sel = first(r, z["t"][s], top >= cut, top)
                    ix = sel[valid[sel, who[sel]]]
                    hit = ix[~truth[ix, who[ix]]]
                    miss = ix[truth[ix, who[ix]]]
                    if not len(ix):
                        continue
                    calls.append(
                        dict(
                            split=split,
                            cut=cut,
                            rounds=len(ids),
                            calls=len(sel),
                            censored=len(sel) - len(ix),
                            hits=len(hit),
                            mean=top[ix].mean(),
                            observed=len(hit) / len(ix),
                        )
                    )
                    if split == "strict" and cut == 0.8 and len(hit) and len(miss):
                        for a in [hit[0], miss[0]]:
                            p = who[a]
                            past = z["x"][s[a], 4, p, :2] - z["x"][s[a], 1, p, :2]
                            future = z["x"][s[a], 6, p, :2] - z["x"][s[a], 4, p, :2]
                            print(
                                ids[r[a]], z["t"][s[a]], p, top[a], past, future, float(past @ future / (past @ past))
                            )
    for key, table in [("result", rows), ("calls", calls)]:
        pd.DataFrame(table).to_csv(OUT / ("crocoiteeuclasezincite" + key + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
