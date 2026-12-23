"""Delayed exposures and attribution by frozen camera controls."""

import numpy as np
import pandas as pd
from crocoiteeuclaseopalscore16 import score
from crocoiteeuclasetopazbank16 import ANGLE, FILE, OUT, SPLITS, load
from crocoiteeuclasetopazbank16 import BASE as PROXY
from crocoiteeuclasetopazbank16 import bank as collect
from crocoiteeuclasetopazduel16 import FILE as DUEL
from crocoiteeuclasetopazduel16 import MODES as NAMES
from crocoiteeuclasetopazrace16 import FILE as RACE
from crocoiteeuclasetopazrace16 import MODES
from crocoitefeedscore16 import units


def main():
    b, z, d, plan = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    with np.load(ANGLE) as a:
        truth = {
            k: a[k].reshape(len(r), 50)
            for k in ["delayed", "attackchange", "awaychange", "stillchange", "latekill", "sustain", "eligible"]
        }
    y = truth["delayed"]
    truth["sustain"] &= y
    live = truth.pop("eligible")
    print({k: (v.sum(), v.any(1).sum(), len(np.unique(r[v.any(1)]))) for k, v in truth.items()})
    rows = []
    with np.load(FILE) as a, np.load(PROXY) as f, np.load(RACE) as c, np.load(DUEL) as extra:
        for split in SPLITS:
            key = split + "_"
            prior, _ = collect(a, f, key)
            bank = {k: c[key + k].reshape(len(r), 50) for k in MODES}
            bank.update({k: extra[key + k].reshape(len(r), 50) for k in NAMES})
            bank.update({k: prior[k] for k in ("delayed", "single", "strong")})
            val = {}
            for mode, p in bank.items():
                assert not p[~live].any()
                q = p.astype(float)
                val[mode] = np.c_[((q - y) ** 2).sum(1), -np.log(np.where(y, q, 1 - q).clip(1e-12)).sum(1)]
            score(rows, d, {"all": plan["all"]}, split, "delayed", val, ["brier", "log"], "duel")
            for name, v in truth.items():
                sub = units(dict(r=ids), r, {name: v.any(1)})
                rank = {k: (~v[np.arange(len(r)), p.argmax(1)]).astype(float)[:, None] for k, p in bank.items()}
                score(rows, d, sub, split, "given", rank, ["miss"], "duel")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasetopaztest.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
