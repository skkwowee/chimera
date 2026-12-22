"""Aegirine. Carry support estimates through trades and the round.

Look for a threatening opponent within a 45 degree cone with a
currently open sight probe, no recorded flash timer and a loaded
gun ready within eight ticks. Gap means the recipient lacks that
gun readiness. Backup requires a different teammate ready and
facing the same threat through an open probe. These are spectator
estimates. Subsets select whole pauses before the first-per-round
comparison. Fixed prices, development only.
"""

import numpy as np
import pandas as pd
from aegirinecover16 import (
    FILE,
    MAIN,
    TEST,
    bank,
    development,
    excluding,
    loadkit,
    local,
    pack,
    read,
    readiness,
    targets,
)
from arfvedsonitescore16 import models
from crocidolitescore16 import terms
from lepidocrocitescore16 import team
from riebeckiteprice16 import OLD, OUT, SAVE, assess_one, injury, label, law, selected
from riebeckiteready16 import FILE as PRIOR


def exposure(z, b, kit, limit=8):
    loaded, delay = readiness(z, kit, "kit")
    ready = loaded & (delay <= limit)

    def feature(i):
        v = b["base"]
        return np.concatenate([v[..., i], v[..., i + 26].transpose(0, 2, 1)], 1)

    attack = (feature(29) >= np.exp(-45 / 12)) & (feature(11) == 0) & ready[:, :, None]
    risk = np.concatenate([attack[:, 5:].transpose(0, 2, 1), attack[:, :5].transpose(0, 2, 1)], 1)
    help_ = excluding(attack[..., None].astype("f"))[..., 0] > 0
    gap = risk & ~ready[..., None]
    return risk, gap, gap & help_


def main():
    z = read()
    m = z["dt"] == 16
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    here = dict(r=z["r"][m])
    risk, gap, backup = exposure(z, bank(z), loadkit(z))
    masks = dict(
        all=np.ones(m.sum(), bool), risk=risk[m].any((1, 2)), gap=gap[m].any((1, 2)), backup=backup[m].any((1, 2))
    )
    print({k: v.sum() for k, v in masks.items()})
    y, t, _ = injury(z)
    idx, _, _, _ = label(z, y, t)
    actual = terms(pack(targets(z)[0][m]))
    truth = team(np.eye(36)[idx[m]])
    killer = local(z)[m] == z["killer"][m, None]
    rows = []
    for s in ("strict", "teams", "maps"):
        raw = {k: v.astype(float) for k, v in models(FILE, z, m, s).items()}
        assert set(raw) == set(MAIN + (TEST if s == "strict" else ()))
        raw["kit"] = selected(PRIOR, z, s, m, ["kit"])["kit"]
        cross = selected(OLD, z, s, m, ["cross"])["cross"].reshape(-1, 25, 3, 3)
        with np.load(SAVE) as f:
            for key in ("r", "tick", "killer", "dt"):
                np.testing.assert_array_equal(f[key], z[key][m])
            rates = f[s + "_base_rates"]
            state = f[s + "_base_state"]
        pred = {}
        for k, v in raw.items():
            u = law(v, cross)
            a = team(u)
            pred[k] = dict(terms(v), balance=a["balance"], joint=a["joint"], win=(rates * u).sum(1))
        for tag, h in masks.items():
            if tag != "all" and s != "strict":
                continue
            for k in ("full", "finish", "fallen", "death", "safe_pair", "switch_pair", "balance", "joint", "win"):
                if tag != "all" and k not in ("full", "finish", "win"):
                    continue
                value = z["win"][m] if k == "win" else (truth if k in ("balance", "joint") else actual)[k]
                forecasts = {key: a[k] for key, a in pred.items() if k in a}
                if k == "win":
                    forecasts["state"] = state
                assess_one(rows, here, fr, s, h, tag, k, value, forecasts, "cover")
        for name, mask in (("trade", killer), ("exposed", gap[m].any(2)), ("supported", backup[m].any(2))):
            for k in ("death", "fallen"):
                assess_one(
                    rows,
                    here,
                    fr,
                    s,
                    masks["all"],
                    name,
                    k,
                    actual[k] * mask,
                    {key: a[k] * mask for key, a in pred.items()},
                    "cover",
                )
        print(s, {k: round(float(((v["win"] - z["win"][m]) ** 2).mean()), 7) for k, v in pred.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "aegirinescore.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
