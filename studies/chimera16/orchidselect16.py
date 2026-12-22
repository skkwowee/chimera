"""Orchid. Name a quiet teammate likely to trade the killer and live.
For a hit the player's first gun exchange must also involve the killer.
On identical Flow-selected clocks, compare proximity, aim, movement,
first shot and first damage forecasts with explicit survival ranking.
Use all eligible clocks and separately the first call per round at 20%.
Other models nominate players only. Same round outcomes for all methods.
Intervals cover the hit rate difference from Flow at fixed predictions.
"""

import nectarscore16 as nectar
import numpy as np
import pandas as pd
from orchidscore16 import OUT, SPLITS, bootstrap, development, first, load, masks, read, targets, unpack


def main():
    z, _ = load()
    d = development()[0]
    t = targets(z)
    rows = []
    for s in SPLITS:
        i, p, _ = read(z, s, "flow")
        use = masks(z, t, i)["multiple"]
        b = np.flatnonzero(use.any(1))
        h = z["i"][i]
        slots = (1 - h // 5)[:, None] * 5 + np.arange(5)
        r = z["r"][i]
        a = np.arange(len(i))
        valid = use[a[:, None], slots]
        pick = (a[:, None], slots)
        role = unpack(z, i, p)[1][pick]
        safe = role[..., 0].sum((2, 3))
        prob = (valid * safe).max(1)
        e = b[prob[b] >= 0.20]
        ix = e[first(r[e], z["tick"][i[e]], prob[e])]
        assert len(np.unique(r[ix])) == len(ix)
        v, q, _ = nectar.read(z, s, "chain")
        np.testing.assert_array_equal(v, i)
        clock, _, partner = nectar.unpack(z, i, q)
        _, alt, _ = read(z, s, "direct")
        now = z["x"][i, 1]
        ray = now[a, h, None, :3] - now[a[:, None], slots, :3]
        before = z["x"][i, 0]
        delta = before[a, h, None, :3] - before[a[:, None], slots, :3]
        dist = np.linalg.norm(ray, axis=2)
        yaw, pitch = np.deg2rad(now[a[:, None], slots, 3:5]).transpose(2, 0, 1)
        look = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)
        align = (ray * look).sum(2) / dist.clip(1)
        move = np.linalg.norm(delta, axis=2) - dist
        scores = dict(
            flow=safe,
            nearest=-dist,
            facing=align,
            closing=move,
            fire=clock[pick].sum(2),
            damage=partner[pick].sum((2, 3)),
            nectar=partner[pick][..., 4].sum(2),
            duel=role.sum((2, 3, 4)),
            direct=unpack(z, i, alt)[1][pick][..., 0].sum((2, 3)),
        )
        actor = (i[:, None], slots)
        good = valid & t["contact"][actor] & (t["opp"][actor] == h[:, None]) & (t["ending"][actor] == 0)
        assert good.sum(1).max() == 1
        late = t["opening"][actor] >= 64
        won = z["frame"].win.to_numpy()[i] == (h >= 5)
        for key, g in (("all", b), ("call", ix)):
            stat = bootstrap(d, r[g])
            for name, score in scores.items():
                choice = np.where(valid, score, -np.inf).argmax(1)
                hit = good[g, choice[g]]
                if name == "flow":
                    reference = hit
                    index = choice[g]
                rows.append(
                    dict(
                        split=s,
                        scope=key,
                        model=name,
                        n=len(g),
                        rounds=len(np.unique(r[g])),
                        possible=good[g].sum(),
                        hits=hit.sum(),
                        false=(~hit).sum(),
                        late=(hit & late[g, choice[g]]).sum(),
                        wins=(hit & won[g]).sum(),
                        changed=(index != choice[g]).sum(),
                        expected_flow=prob[g].mean(),
                        **stat(reference * 1.0 - hit),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "orchidselect.csv", index=False, float_format="%.10f")
    print(out.head(18).to_string(index=False))


if __name__ == "__main__":
    main()
