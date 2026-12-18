"""Actual pre-cut CT grenade throws and teammate backup at +3 seconds.

Use scored development demos only. The inventory proxy counts losses by
actors alive through cutoff. No arrival can be observed for unlinked rows.
"""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts
from objectives15 import DemoParser, sources

KINDS = ["smokegrenade", "flashbang", "hegrenade", "molotov", "incgrenade"]


def extract(f):
    names = f.series.astype(str) + "/" + f.demo
    out = np.zeros((len(f), 5, 5), bool)
    done = set()
    for path, name in sources():
        if name not in set(names):
            continue
        ix = np.flatnonzero(names == name)
        ticks = np.load(OUT / "smokecenters_local" / (name.replace("/", "_") + ".npz"))["rounds"]
        parser = DemoParser(str(path))
        table = dict(parser.parse_events(["grenade_thrown", "weapon_fire"]))
        event = table.get("grenade_thrown")
        if event is None or not len(event):
            event = table["weapon_fire"].copy()
            event["weapon"] = event.weapon.str.removeprefix("weapon_")
            assert event.weapon.isin(KINDS).any()
            print("fire fallback", len(done), flush=True)
        roster = parser.parse_ticks(["team_num", "health"], ticks=ticks[:, 0].tolist())
        roster = roster[(roster.team_num == 3) & (roster.health > 0)]
        for k, local in f.iloc[ix].groupby("round").indices.items():
            rows = ix[local]
            start, end = ticks[k - 1]
            actors = sorted(roster[roster.tick == start].steamid.tolist())
            assert len(actors) == 5
            now = start + 64 * f.seconds.to_numpy()[rows]
            for e in event[(event.tick >= start) & (event.tick < end) & event.weapon.isin(KINDS)].itertuples():
                if pd.isna(e.user_steamid) or int(e.user_steamid) not in actors:
                    continue
                mask = (now >= e.tick) & (now - e.tick < 128)
                out[rows[mask], actors.index(int(e.user_steamid)), KINDS.index(e.weapon)] = True
        done.add(name)
        if len(done) % 10 == 0:
            print(len(done), out.sum(), flush=True)
    assert done == set(names)
    return out


def main():
    dev = load_forecasts()[0]
    _, h, _, _ = development()
    data = np.load(OUT / "splitall-local.npz")
    r = data["use"]
    live = h[r, -1, 5:, 5] > 0
    local = (data["before"][:, 0] <= 750) & live
    sel = (r < len(dev)) & (local.sum(1) == 1)
    r = r[sel]
    local = local[sel]
    live = live[sel]
    deputy = live & ~local
    after = (data["after"][sel, 0] <= 750) & data["live"][sel]
    backup = (after & deputy).any(1)
    held = (after & local).any(1)
    near = np.where(deputy, data["before"][sel, 0], np.inf).min(1)
    f = dev.iloc[r]
    throws = extract(f)
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, -5:, 5:, 1:6]
    loss = (inv[:, 1:] < inv[:, :-1]).any(1)
    contact = np.load(DEST / "contact_local.npy", mmap_mode="r")[r, -4:].any(1)
    recent = ((contact[:, 5:, :5].any(2) | contact[:, :5, 5:].any(1)) & local).any(1)
    rec = []
    for role, group in dict(anchor=local, other=deputy).items():
        used = (throws.any(2) & group).any(1)
        proxy = (loss.any(2) & group).any(1)
        stock = ((inv[:, 0] > 0).any(2) & group).any(1)
        for scope, flag in dict(
            all=np.ones(len(r), bool),
            possible=near <= 1500,
            quiet=~recent,
            contact=recent,
            stocked=stock,
            close=near <= 1100,
            mid=(near > 1100) & (near <= 1500),
            far=near > 1500,
        ).items():
            for kind, m in dict(
                all=np.ones(len(r), bool),
                threw=used,
                no_throw=~used,
                loss=proxy,
                stock=stock,
                smoke=(throws[:, :, 0] & group).any(1),
                flash=(throws[:, :, 1] & group).any(1),
                he=(throws[:, :, 2] & group).any(1),
                fire=(throws[:, :, 3:].any(2) & group).any(1),
            ).items():
                use = flag & m
                if not use.any():
                    continue
                rec.append(
                    dict(
                        role=role,
                        scope=scope,
                        action=kind,
                        n=use.sum(),
                        series=f.series.iloc[use].nunique(),
                        throws=used[use].sum(),
                        losses=proxy[use].sum(),
                        both=(used & proxy & use).sum(),
                        backup=backup[use].sum(),
                        rate=backup[use].mean(),
                        reinforced=(backup & held & use).sum(),
                        replaced=(backup & ~held & use).sum(),
                        contact=recent[use].mean(),
                        nearest=np.median(near[use]),
                    )
                )
    tab = pd.DataFrame(rec)
    tab.to_csv(OUT / "splitnade.csv", index=False)
    print(
        tab[(tab.scope == "all") | ((tab.action.isin(["threw", "no_throw"])) & (tab.role == "anchor"))]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
