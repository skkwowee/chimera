"""Riebeckite. Does a current gun improve ten-player predictions?

Hold the learned opposing associations and Akaganeite branch
prices fixed as the individual forecasts change. Then separately
test repricing these outcomes with extra equipment inputs. Reuse
the held development splits. All readings at +250 ms and first
per round. Additional slices use only prefix poses and items.
Series intervals keep predictions fixed.
"""

import numpy as np
import pandas as pd
from crocidolitescore16 import terms
from lepidocrocitescore16 import team
from riebeckiteprice16 import OLD, OUT, SAVE, assess_one, injury, label, law, selected
from riebeckiteready16 import FILE, MAIN, TEST, development, loadkit, pack, read, targets


def main():
    z = read()
    m = z["dt"] == 16
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    here = dict(r=z["r"][m])
    x, family, changed = loadkit(z)
    live = z["state"][m, :, 5] > 0
    awp = (family[m, 1, :, 0] & live).any(1)
    shifted = (changed[m] & live).any(1)
    y, t, _ = injury(z)
    idx, _, _, _ = label(z, y, t)
    actual = terms(pack(targets(z)[0][m]))
    truth = team(np.eye(36)[idx[m]])
    rows = []
    for s in ("strict", "teams", "maps"):
        raw = selected(FILE, z, s, m, MAIN + TEST)
        base = selected(OLD, z, s, m, ["flat", "cross"])
        raw["flat"] = base["flat"]
        cross = base["cross"].reshape(-1, 25, 3, 3)
        with np.load(SAVE) as f:
            for key in ("r", "tick", "killer", "dt"):
                np.testing.assert_array_equal(f[key], z[key][m])
            rates = f[s + "_base_rates"]
            extra = f[s + "_kit_rates"]
            state = f[s + "_base_state"]
        pred = {}
        for k, v in raw.items():
            u = law(v, cross)
            a = team(u)
            pred[k] = dict(
                terms(v), balance=a["balance"], joint=a["joint"], win=(rates * u).sum(1), reprice=(extra * u).sum(1)
            )
        for tag, h in (("all", np.ones(m.sum(), bool)), ("awp", awp), ("switch", shifted)):
            if tag != "all" and s != "strict":
                continue
            for k in ("full", "finish", "fallen", "death", "safe_pair", "balance", "joint", "win"):
                if tag != "all" and k not in ("full", "finish", "win"):
                    continue
                value = z["win"][m] if k == "win" else (truth if k in ("balance", "joint") else actual)[k]
                models = {key: a[k] for key, a in pred.items()}
                if k == "win":
                    models.update(state=state, reprice=pred["kit"]["reprice"])
                assess_one(rows, here, fr, s, h, tag, k, value, models, "kit")
        print(s, {k: round(float(((v["win"] - z["win"][m]) ** 2).mean()), 7) for k, v in pred.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "riebeckitescore.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
