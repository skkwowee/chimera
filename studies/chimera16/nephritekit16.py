"""Nephrite. Exact inventory at the original injury and +32 only.

Spectator inputs. Extract all ten slots at both ticks, verify roster
and health against the Malachite cache. Later weapons are never used.
An equipped firearm with rounds and no reload is a readiness proxy.
Being able to shoot immediately is not established by these fields.
"""

import numpy as np
import pandas as pd
from costhurt16 import ALIASES, GUNS, DemoParser, sources
from history16 import development
from malachitebank16 import OUT, at
from malachitebank16 import load as source
from refugegrid16 import read

ROOT = OUT / "nephritekit_local"
BANK = OUT / "nephritekit-local.npz"


def weapon(v):
    raw = "".join(c for c in str(v).lower() if c.isalnum())
    return ALIASES.get(raw, raw)


def load():
    z = source()
    with np.load(BANK) as f:
        for k in ("r", "tick", "v"):
            np.testing.assert_array_equal(f[k], z[k])
        z.update(dict(f))
    return z


def parse(path, ticks, starts):
    tab = DemoParser(str(path)).parse_ticks(
        ["team_num", "health", "inventory", "has_helmet", "has_defuser", "active_weapon_name"],
        ticks=np.unique(np.r_[starts, ticks.ravel()]).tolist(),
    )
    tab = tab[tab.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    rifle = {"ak47", "m4a1", "m4a1_silencer", "sg553", "aug", "famas", "galilar", "sg556"}
    snipers = {"awp", "ssg08", "g3sg1", "scar20"}
    awp = {"awp"}
    active = tab.active_weapon_name.fillna("").apply(weapon)
    items = tab.inventory.apply(lambda a: set(map(weapon, a)) if isinstance(a, list) else set())
    table = tab[["health", "has_helmet", "has_defuser"]].copy()
    for k, group in enumerate((GUNS, rifle, snipers, awp)):
        table[f"held{k}"] = active.isin(group)
        table[f"own{k}"] = items.apply(lambda a, group=group: bool(a & group))
    for k in ("c4explosive", "smokegrenade", "flashbang", "highexplosivegrenade", "molotov", "incendiarygrenade"):
        table[k] = items.apply(lambda a, k=k: k in a)
    out = np.zeros((len(starts), 2, 10, table.shape[1]), "f")
    for start in np.unique(starts):
        f = tab.loc[start]
        people = [j for s in (2, 3) for j in sorted(f.index[(f.team_num == s) & (f.health > 0)])]
        assert len(people) == 10
        sel = starts == start
        ix = pd.MultiIndex.from_product([ticks[sel].ravel(), people])
        out[sel] = table.reindex(ix).to_numpy(dtype="f", na_value=0).reshape(-1, 2, 10, table.shape[1])
    return out


def main():
    ROOT.mkdir(exist_ok=True)
    z = source()
    b = read()
    ix = pd.MultiIndex.from_arrays([b[k] for k in ("r", "tick", "j")]).get_indexer(
        pd.MultiIndex.from_arrays([z[k] for k in ("r", "tick", "v")])
    )
    assert ix.min() >= 0
    start = b["start"][ix]
    ticks = z["tick"][:, None] + np.array([0, 32])
    rows = development()[0].iloc[z["r"]].reset_index(drop=True)
    groups = rows.groupby(rows.series.astype(str) + "/" + rows.demo).indices
    paths = {k: p for p, k in sources() if k in groups}
    assert len(groups) == len(paths) == 83
    full = np.zeros((len(rows), 2, 10, 17), "f")
    for m, (key, idx) in enumerate(groups.items()):
        file = ROOT / (key.replace("/", "_") + ".npz")
        if not file.exists():
            x = parse(paths[key], ticks[idx], start[idx])
            np.savez(file, ticks=ticks[idx], state=x)
        with np.load(file) as f:
            np.testing.assert_array_equal(f["ticks"], ticks[idx])
            full[idx] = f["state"]
        if m % 10 == 0:
            print(m, flush=True)
    out = {k: z[k] for k in ("r", "v", "tick")}
    for i, h in enumerate((0, 32)):
        now = at(z, h)["ten_x"][:, -1]
        np.testing.assert_array_equal(full[:, i, :, 0], now[:, :, 5])
        ready = (full[:, i, :, 3] > 0) & (now[:, :, 8] > 0) & (now[:, :, 9] == 0)
        inv = np.concatenate([full[:, i, :, 1:], ready[:, :, None]], 2) * z["ten_live"][:, :, None]
        print(h, inv.sum((0, 1)), flush=True)
        assert inv[:, :, 2].sum() > 10000 and inv[:, :, 9].sum() > 1000
        out[f"kit{h}"] = inv
    if BANK.exists():
        with np.load(BANK) as f:
            for k, v in out.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        np.savez(BANK, **out)


if __name__ == "__main__":
    main()
